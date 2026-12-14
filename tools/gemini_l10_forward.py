"""Experiment 3 Stage D: Full 64-layer forward across 6 matched profiles with direct KL(fresh_native || arm)
AND KL(shipped || arm), plus paired source-group bootstrap intervals.

Profiles:
  0: shipped      (unchanged HBP 3.25)
  1: repeat       (unchanged HBP 3.25 exact-repeat drift check)
  2: fresh_native (all 224 union experts re-encoded at native L10 3/3 + L40 4/4)
  3: balanced     (64 L10 2/2 + 64 L40 2/2, rest of union at fresh_native; saves 1,536 MiB)
  4: fixed_128    (128 L10 2/2 + 32 L40 2/2, rest of union at fresh_native; saves 1,536 MiB)
  5: aggressive   (160 L10 2/2 + 16 L40 2/2, rest of union at fresh_native; saves 1,536 MiB)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kl_depth_probe import (
    ErgoRMSNorm,
    SmallCache,
    layout,
    pack,
    process_chunks,
    rp,
    save,
    selection,
)

BASE = ROOT / "runs/gemini-l10-l40"
MAT = BASE / "matrices"
OUT = BASE / "forward"
PROFILES = ["shipped", "repeat", "fresh_native", "balanced", "fixed_128", "aggressive"]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_inputs():
    panel, N = selection()
    selected = read(ROOT / "runs/depth-a/design.json")
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    plan = read(BASE / "plan.json")
    union = {10: plan["union"]["10"], 40: plan["union"]["40"]}
    alloc = {10: plan["layers"]["10"], 40: plan["layers"]["40"]}
    paths = {}
    for l in (10, 40):
        for e in union[l]:
            st = read(MAT / f"l{l:02d}e{e:03d}.json")
            assert st["complete"] and st["layer"] == l and st["expert"] == e
            for fn, h in st["sha"].items():
                assert sha256(MAT / fn) == h
                paths[fn] = h
    assert len(paths) == 224 * 4
    design = dict(
        panel=selected["panel"],
        profiles=PROFILES,
        N=N,
        matrices=paths,
        plan=plan,
        code={
            p.name: sha256(p)
            for p in [Path(__file__), Path(rp.__file__), Path(__file__).with_name("kl_depth_probe.py")]
        },
    )
    return panel, N, union, alloc, design


def load_trellis_pair_cpu(l: int, e: int, k: int, base_exp: dict) -> dict:
    changed = base_exp.copy()
    for proj, tag in (("up_proj", f"u{k}"), ("down_proj", f"d{k}")):
        t = load_file(str(MAT / f"l{l:02d}e{e:03d}-{tag}.safetensors"), device="cpu")
        assert "mul1" in t and t["trellis"].shape[-1] == 16 * k
        changed[proj] = tuple(t[s] for s in ("trellis", "suh", "svh"))
    return changed


def variants_for_cpu(layer, l: int, union: dict, alloc: dict):
    """Store all variant trellises on CPU and keep ONLY one active profile on GPU at a time."""
    if l not in union:
        return {}
    nat_k = 3 if l == 10 else 4
    out = {}
    for e in union[l]:
        ship_gpu = layer.experts[e]
        ship_cpu = ship_gpu.copy()
        for proj in ("up_proj", "down_proj"):
            ship_cpu[proj] = tuple(t.cpu() for t in ship_gpu[proj])
        # Free GPU copy immediately so peak VRAM stays <= baseline layer VRAM!
        layer.experts[e] = ship_cpu
        fresh = load_trellis_pair_cpu(l, e, nat_k, ship_cpu)
        low2 = load_trellis_pair_cpu(l, e, 2, ship_cpu)
        out[e] = {
            "shipped": ship_cpu,
            "repeat": ship_cpu,
            "fresh_native": fresh,
            "balanced": low2 if e in alloc[l]["balanced"] else fresh,
            "fixed_128": low2 if e in alloc[l]["fixed_128"] else fresh,
            "aggressive": low2 if e in alloc[l]["aggressive"] else fresh,
        }
    torch.cuda.empty_cache()
    return out


def activate_profile(layer, variants: dict, profile: str) -> None:
    """Move only the current profile's variant trellises onto GPU, releasing previous ones."""
    if not variants:
        return
    # Drop previous GPU references first so peak VRAM never doubles during swap
    for e in variants:
        layer.experts[e] = None
    torch.cuda.empty_cache()
    for e, vals in variants.items():
        src = vals[profile]
        dst = src.copy()
        for proj in ("up_proj", "down_proj"):
            dst[proj] = tuple(t.to("cuda:0", non_blocking=True) for t in src[proj])
        layer.experts[e] = dst
    torch.cuda.synchronize()


@torch.no_grad()
def score_dual_ref(path: Path, out: Path, panel: list[dict], N: int, profiles: list[str]) -> None:
    """Score EVERY arm against BOTH shipped (idx 0) AND fresh_native (idx 2) directly from logits!"""
    with safe_open(str(pack / "top.safetensors"), framework="pt", device="cuda:0") as f:
        norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        norm.weight.data = f.get_tensor("norm.weight")
        head = rp.reconstruct(
            f.get_tensor("output.trellis"),
            f.get_tensor("output.suh"),
            f.get_tensor("output.svh"),
            dtype=torch.bfloat16,
            col_chunk=8192,
        )
    state = np.memmap(path, dtype=np.float32, mode="c", shape=(len(profiles), N, 8192))
    # Metrics per (doc, profile, pos_bucket[4], flag[3], 7):
    # [count, kl_vs_ship, dis_vs_ship, kl_vs_fresh, dis_vs_fresh, nll, acc]
    metrics = np.zeros((len(panel), len(profiles), 4, 3, 7), dtype=np.float64)

    for j, r in enumerate(panel):
        a = r["offset"]
        flags = r["flags"][1:]
        targets = np.array(r["ids"][1:])
        sel = np.flatnonzero(flags)
        pos = np.searchsorted([512, 2048, 4096], sel + 2)
        for h0 in range(0, len(sel), 384):
            q = sel[h0 : h0 + 384]
            labels = torch.as_tensor(targets[q], device=rp.DEV)

            # First compute the two reference distributions (shipped=0, fresh_native=2)
            refs = {}
            for ref_idx in (0, 2):
                x = torch.from_numpy(state[ref_idx, a + q]).to(rp.DEV)
                logits = torch.mm(norm(x).bfloat16(), head, out_dtype=torch.float32)
                logp = logits.log_softmax(-1)
                refs[ref_idx] = (logp, logp.exp(), logp.argmax(1))
                del logits

            ref0_lp, ref0_p, ref0_pred = refs[0]
            ref2_lp, ref2_p, ref2_pred = refs[2]

            for b, name in enumerate(profiles):
                if b in refs:
                    logp, _, pred = refs[b]
                else:
                    x = torch.from_numpy(state[b, a + q]).to(rp.DEV)
                    logits = torch.mm(norm(x).bfloat16(), head, out_dtype=torch.float32)
                    logp = logits.log_softmax(-1)
                    pred = logp.argmax(1)
                    del logits

                kl_ship = ((ref0_lp - logp) * ref0_p).sum(-1)
                kl_fresh = ((ref2_lp - logp) * ref2_p).sum(-1)
                stats = (
                    torch.stack(
                        [
                            torch.ones_like(kl_ship),
                            kl_ship,
                            (ref0_pred != pred).float(),
                            kl_fresh,
                            (ref2_pred != pred).float(),
                            -logp.gather(1, labels[:, None]).flatten(),
                            (pred == labels).float(),
                        ],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(stats).all()
                np.add.at(metrics[j, b], (pos[h0 : h0 + len(q)], flags[q]), stats)
                if b not in refs:
                    del logp
            del refs, ref0_lp, ref0_p, ref0_pred, ref2_lp, ref2_p, ref2_pred
        rp.log("scored", j + 1, len(panel))

    np.save(out / "metrics.npy", metrics)
    # Build aggregate scores.json
    summary = {}
    for b, name in enumerate(profiles):
        summary[name] = {}
        for grp, m in [
            ("assistant", metrics[:, b]),
            ("tool", metrics[:, b, :, [2], :]),
            ("non_tool", metrics[:, b, :, [1], :]),
        ]:
            v = m.reshape(-1, 7).sum(0)
            summary[name][grp] = (
                dict(
                    tokens=int(v[0]),
                    kl_vs_ship=v[1] / v[0],
                    disagree_vs_ship=v[2] / v[0],
                    kl_vs_fresh=v[3] / v[0],
                    disagree_vs_fresh=v[4] / v[0],
                    nll=v[5] / v[0],
                    accuracy=v[6] / v[0],
                )
                if v[0]
                else {}
            )
    save(out / "scores.json", summary)

    # Paired source-group bootstrap (10,000 draws) across all scopes and key contrasts
    groups, g_idx = np.unique([r["group"] for r in panel], return_inverse=True)
    rng = np.random.default_rng(2026)
    w_boot = rng.multinomial(len(groups), np.repeat(1.0 / len(groups), len(groups)), 10000)

    scopes = [
        ("assistant/all", [0, 1, 2, 3], [1, 2]),
        ("tool/all", [0, 1, 2, 3], [2]),
        ("non_tool/all", [0, 1, 2, 3], [1]),
        ("assistant/1-512", [0], [1, 2]),
        ("assistant/513-2048", [1], [1, 2]),
        ("assistant/2049-4096", [2], [1, 2]),
        ("assistant/4097-8192", [3], [1, 2]),
        ("tool/1-512", [0], [2]),
        ("tool/513-2048", [1], [2]),
        ("tool/2049-4096", [2], [2]),
        ("tool/4097-8192", [3], [2]),
    ]
    metric_names = [
        "kl_vs_ship",
        "disagree_vs_ship",
        "kl_vs_fresh",
        "disagree_vs_fresh",
        "nll",
        "accuracy",
    ]
    contrasts = [
        ("fixed_minus_bal", 4, 3),
        ("aggr_minus_bal", 5, 3),
        ("aggr_minus_fixed", 5, 4),
        ("bal_minus_fresh", 3, 2),
        ("fixed_minus_fresh", 4, 2),
        ("aggr_minus_fresh", 5, 2),
        ("fresh_minus_ship", 2, 0),
    ]

    paired = {"by_group": {}}
    for sc_name, p_ix, f_ix in scopes:
        x = metrics[:, :, p_ix][:, :, :, f_ix].sum((2, 3))  # (docs, 6, 7)
        totals = np.zeros((len(groups), len(profiles), 7), dtype=np.float64)
        np.add.at(totals, g_idx, x)
        n_tok = totals[:, 0, 0]
        if n_tok.sum() == 0:
            continue
        boot_n = w_boot @ n_tok
        valid = boot_n > 0
        rec = {"n": int(n_tok.sum()), "groups": int((n_tok > 0).sum())}
        for mi, mname in enumerate(metric_names, 1):
            means = totals[:, :, mi].sum(0) / n_tok.sum()
            mrec = {profiles[b]: float(means[b]) for b in range(len(profiles))}
            for cname, ia, ib in contrasts:
                diff = totals[:, ia, mi] - totals[:, ib, mi]
                ci = np.quantile((w_boot[valid] @ diff) / boot_n[valid], [0.025, 0.975])
                mrec[cname] = [float(means[ia] - means[ib]), float(ci[0]), float(ci[1])]
            rec[mname] = mrec
        paired["by_group"][sc_name] = rec
    save(out / "paired.json", paired)
    rp.log("completed dual-ref scoring", out)


@torch.no_grad()
def main() -> None:
    panel, N, union, alloc, design = load_inputs()
    rows, n = layout(panel, PROFILES)
    group = rp.plan_chunks(panel, 65536, 8192)
    plans = []
    for j, profile in enumerate(PROFILES):
        for p in group:
            ix = [j * len(panel) + r for r in p["rows"]]
            plans.append(
                dict(
                    rows=ix,
                    batches=[[r] for r in ix],
                    profile=profile,
                    a=j * N + p["a"],
                    z=j * N + p["z"],
                )
            )
    config = AutoConfig.from_pretrained(str(pack))
    config._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT / "design.json"
    progress = OUT / "progress.json"
    files = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/route-state")) / ("gemini-l10-l40." + ext) for ext in ("a", "b")]
    if marker.exists():
        assert read(marker) == design
    else:
        assert not progress.exists() and not any(f.exists() for f in files)
        save(marker, design)
    state = read(progress) if progress.exists() else dict(layer=-1, chunks_done=[])
    if state.get("embedded"):
        assert all(f.stat().st_size == 32768 * n for f in files)
    states = [rp.StateFile(f, n, max(p["z"] - p["a"] for p in plans)) for f in files]
    if not state.get("embedded"):
        off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
        assert dt == "F32"
        emb = np.memmap(pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape))
        for p in group:
            ix, inv = np.unique(np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True)
            vals = emb[ix][inv]
            for j in range(len(PROFILES)):
                states[0].write_host(p["a"] + j * N, vals)
            del vals
        states[0].sync()
        del emb
        state["embedded"] = True
        save(progress, state)

    masks = SmallCache(config)
    for l in range(state["layer"] + 1, 64):
        start = time.monotonic()
        layer = rp.Layer(config, l, pack / f"layer-{l:03d}.safetensors")
        variants = variants_for_cpu(layer, l, union, alloc)
        active_prof = [None]

        def compute(i, p, h):
            if variants and p["profile"] != active_prof[0]:
                activate_profile(layer, variants, p["profile"])
                active_prof[0] = p["profile"]
            rp.attention_half(layer, masks, h, rows, p, p["a"])
            result = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if result is not None:
                path = OUT / f"route-{l:02d}-{i:02d}.npy"
                with path.open("wb") as f:
                    np.save(f, result[0])
                    f.flush()
                    os.fsync(f.fileno())

        def commit(i):
            state["chunks_done"].append(i)
            save(progress, state)
            rp.log("layer", l, "chunk", i + 1, "/", len(plans), round(time.monotonic() - start, 1))

        process_chunks(
            plans,
            state["chunks_done"],
            states[l % 2],
            states[(l + 1) % 2],
            compute,
            [],
            commit,
            release=torch.cuda.empty_cache,
        )
        if l:
            idx = np.concatenate(
                [np.load(OUT / f"route-{l:02d}-{i:02d}.npy") for i in range(len(plans))]
            ).reshape(len(PROFILES), N, 8)
            ov_ship = {
                PROFILES[j]: float((idx[0, :, :, None] == idx[j, :, None, :]).any(-1).mean())
                for j in range(len(PROFILES))
            }
            ov_fresh = {
                PROFILES[j]: float((idx[2, :, :, None] == idx[j, :, None, :]).any(-1).mean())
                for j in range(len(PROFILES))
            }
            save(OUT / f"overlap-{l:02d}.json", {"vs_shipped": ov_ship, "vs_fresh_native": ov_fresh})
            rp.log("overlap_vs_fresh", ov_fresh)
        state.update(layer=l, chunks_done=[])
        save(progress, state)
        del variants, layer
        masks.cache.clear()
        torch.cuda.empty_cache()

    for s in states:
        s.f.close()
    score_dual_ref(files[0], OUT, panel, N, PROFILES)
    # Clean up large state files after verified scoring
    for f in files:
        if f.exists():
            f.unlink()


if __name__ == "__main__":
    main()
