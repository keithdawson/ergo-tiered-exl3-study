"""2.90 routed bpw: local BF16 swap test and EP4 trace replay. CPU only, fit data only."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
from collections import Counter
import csv, json, heapq
import numpy as np
import ep4_replay as ep
import pilot_placement as p
from overnight_review import verify

out = p.root / "runs/check-290"
out.mkdir(exist_ok=True)


def write(name, data):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def swap():
    samples = [x for x in verify() if x["native"] == [4, 4]]
    assert len(samples) == 48
    samples.sort(key=lambda x: p.score[x["layer"] - 1, x["expert"]] * p.lw[x["layer"] - 1])
    rows = []

    def run(n, indices):
        keys = np.full(48, 3)
        keys[indices[: 5 + n]] = 2
        if n:
            keys[indices[-n:]] = 4
        assert keys.sum() * 8 == 1112
        return np.array(
            [
                s["scores"][f"u{k}d{k}"][field]
                for s, k in zip(samples, keys)
                for field in ["gated_sse", "gated_ref", "tool_sse", "tool_ref"]
            ]
        ).reshape(-1, 4)

    rng = np.random.default_rng(61213)
    base = run(0, np.arange(48))
    for n in range(22):
        x = run(n, np.arange(48))
        a, b, c, d = x.sum(0)
        rows.append(
            dict(
                promoted=n,
                n22=n + 5,
                n33=43 - 2 * n,
                n44=n,
                MiB=1112,
                rms=np.sqrt(a / b),
                tool_rms=np.sqrt(c / d),
                power_vs_base=a / base[:, 0].sum(),
                tool_power_vs_base=c / base[:, 2].sum(),
                delta_L35=(x - base)[:, :1][[s["layer"] == 35 for s in samples]].sum(),
                delta_L40=(x - base)[:, :1][[s["layer"] == 40 for s in samples]].sum(),
                delta_L60=(x - base)[:, :1][[s["layer"] == 60 for s in samples]].sum(),
            )
        )
    write("pilot", rows)
    # Is the result carried by one sampled expert? Drop each *contribution*, keep both masks fixed.
    x = run(6, np.arange(48))
    for k in [0, 2]:
        loo = (x[:, k].sum() - x[:, k]) / (base[:, k].sum() - base[:, k])
        print("leave-one contribution out power ratio", k, loo.min(), loo.max())
    for i in range(3):
        s = samples[16 * i : 16 * i + 16]
        print("locations", i, Counter(x["layer"] for x in s))
    print("hot", [(x["layer"], x["expert"]) for x in samples[-6:]])
    print("cold", [(x["layer"], x["expert"]) for x in samples[:11]])


def force_place(rank, mb, cap, force):
    # Balance CPU read load across layers on each rank, debit any forced exceptions first.
    cpu = force.copy()
    for r in range(4):
        local = rank == r
        used = mb[local & ~cpu].sum()
        choices = []
        orders = []
        for l in range(63):
            cand = np.flatnonzero(local[l] & ~cpu[l])
            order = cand[p.dispatch[l, cand].argsort()]
            orders.append(order)
            cost = (p.dispatch[l] * mb[l])[cpu[l] & local[l]].sum()
            if len(order):
                e = order[0]
                heapq.heappush(choices, (cost + p.dispatch[l, e] * mb[l, e], l, 0))
        while used > cap * 1024:
            price, l, j = heapq.heappop(choices)
            e = orders[l][j]
            cpu[l, e] = True
            used -= mb[l, e]
            if j + 1 < len(orders[l]):
                e = orders[l][j + 1]
                heapq.heappush(choices, (price + p.dispatch[l, e] * mb[l, e], l, j + 1))
        assert mb[local & ~cpu].sum() <= cap * 1024
    assert cpu[force].all()
    return cpu


def replay():
    native = np.load(ep.folder / "2.9.npz")
    choices = json.loads((p.out / "limited-cpu.json").read_text())
    schedules = {}
    info = {}

    def add(name, u, d, rank, force):
        mb = 4 * (u + d) + 80 / 1024
        assert (u + d).sum() == 93536
        info[name] = dict(
            pairs={
                f"{a}/{b}": int(((u == a) & (d == b)).sum())
                for a, b in set(zip(u.ravel(), d.ravel()))
            },
            forced=int(force.sum()),
            late=int(force[31:].sum()),
            proxy=float(p.noise(u, d)),
        )
        for cap in [72, 76, 78, 80]:
            cpu = force_place(rank, mb, cap, force)
            if name == "native" and cap in [72, 76]:
                assert np.array_equal(cpu, native[f"anti_{cap}_minimax"])
            schedules[name, cap] = (mb, rank, cpu, force, (u == 4) & (d == 4))

    u, d, rank = native["u"], native["d"], native["anti"]
    add("native", u, d, rank, np.zeros_like(rank, bool))
    add("force44", u, d, rank, (u == 4) & (d == 4))
    add("force_any4", u, d, rank, (u == 4) | (d == 4))
    for k, n in [(3, 0), (3, 32), (4, 0)]:
        u, d, _ = p.pl.solve_dual_bucket_dp(
            2.90 - n / 128 / 126, p.score, p.score, p.lw, p.up, p.dn, max_bits=k
        )
        ranks = []
        for l in range(63):
            hot = (u[l] + d[l]) > 4
            r = ep.balanced(hot, p.dispatch[l])
            ranks.append(ep.partition(ep.trace(l)[ep.ix], hot, r, p.dispatch[l]))
        rank = np.stack(ranks)
        if not n:
            add(f"K{k}", u, d, rank, np.zeros_like(rank, bool))
        else:
            for mode in ("impact", "limited", "already"):
                force = np.zeros_like(rank, bool)
                for l, e in choices[f"2.90_{mode}_32"]["exceptions"]:
                    assert u[l - 1, e] == d[l - 1, e] == 3
                    force[l - 1, e] = True
                add(mode, np.where(force, 4, u), np.where(force, 4, d), rank, force)
    (out / "schedules.json").write_text(json.dumps(info, indent=1))
    tests = dict(ep.tests)
    tests.update(C8T5=ep.batches(8, 5))
    # The first five tests match the original 1,024 dev context draws. T=5 approximates narrower verification.
    result = []
    for l in range(63):
        dev = ep.trace(l)[ep.dev]
        cols = []
        for mb, rank, cpu, force, wide in schedules.values():
            gpu = np.eye(4)[rank[l]] * (~cpu[l])[:, None]
            cols.append(np.column_stack([gpu, cpu[l], cpu[l] & wide[l], force[l]]) * mb[l, :, None])
        mat = np.hstack(cols).astype("f")
        masks = np.stack([v[2][l] for v in schedules.values()], axis=1).astype("f")
        for name, batch in tests.items():
            ids = dev[batch].reshape(len(batch), -1)
            active = np.zeros((len(ids), 256), np.float32)
            active[np.arange(len(ids))[:, None], ids] = 1
            mult = np.zeros_like(active)
            np.add.at(mult, (np.arange(len(ids))[:, None], ids), 1)
            # Desktop-calibrated multiplicity stress test following the local moe_perf model.
            equiv = np.where(mult <= 1, mult, 0.58 * mult) @ masks
            decode = equiv * (8192 * 4096 * 2) / (2 * 88 * 3.8e3 * 0.87 * 4.9)
            loads = (active @ mat).reshape(len(ids), len(schedules), 7)
            for j, (mode, cap) in enumerate(schedules):
                # Demand is counted in MiB. Each expert read once per batch. No transfer or compute time.
                g = loads[:, j, :4].max(1)
                h = loads[:, j, 4]
                w = loads[:, j, 5]
                f = loads[:, j, 6]
                gpu = g * 2**20 / 1.5e6
                cpu = h * 2**20 / 9e5
                stall = np.maximum(cpu - gpu, 0)
                pair = np.maximum(cpu, decode[:, j])
                pess = np.maximum(cpu * 1.2, decode[:, j] * 4.9 / 4.0)
                zero = np.zeros_like(cpu)
                result.append(
                    dict(
                        mode=mode,
                        cap=cap,
                        case=name,
                        layer=l + 1,
                        rank_mib=g.mean(),
                        cpu_mib=h.mean(),
                        cpu44_mib=w.mean(),
                        any44=(w > 0).mean(),
                        cpu_bound=(stall > 0).mean(),
                        stall_us=stall.mean(),
                        pair_bound=(pair > gpu).mean(),
                        pair_us=np.maximum(pair - gpu, 0).mean(),
                        pair_given=((pair > gpu) & (w > 0)).mean(),
                        pess_us=np.maximum(pess - gpu, 0).mean(),
                        p95_us=np.percentile(stall, 95),
                        total_us=np.maximum(cpu, gpu).mean(),
                        bound_with44=((stall > 0) & (w > 0)).mean(),
                        any_force=(f > 0).mean(),
                        bound_with_force=((stall > 0) & (f > 0)).mean(),
                        stall_with_force_us=np.where(f > 0, stall, 0).mean(),
                        force_flips=((stall > 0) & ((h - f) * 2**20 / 9e5 <= gpu) & (f > 0)).mean(),
                        stall750_us=np.maximum(h * 2**20 / 7.5e5 - gpu, zero).mean(),
                    )
                )
        if l % 10 == 0:
            print("replayed layer", l + 1, flush=True)
    write("layers", result)
    summary = []
    for mode, cap in schedules:
        for case in tests:
            r = [x for x in result if x["mode"] == mode and x["cap"] == cap and x["case"] == case]
            for group, subset in [("all", r), ("late", r[31:]), ("early", r[:31])]:
                avg = {
                    k: float(np.mean([s[k] for s in subset]))
                    for k in list(subset[0])[4:]
                    if k != "p95_us"
                }
                worst = max(subset, key=lambda s: s["stall_us"])
                summary.append(
                    dict(
                        mode=mode,
                        cap=cap,
                        case=case,
                        group=group,
                        **avg,
                        worst_layer=worst["layer"],
                        worst_mean=worst["stall_us"],
                        conditional44=avg["bound_with44"] / avg["any44"] if avg["any44"] else "",
                        conditional_force=avg["bound_with_force"] / avg["any_force"]
                        if avg["any_force"]
                        else "",
                    )
                )
    write("summary", summary)


if __name__ == "__main__":
    swap()
    replay()
