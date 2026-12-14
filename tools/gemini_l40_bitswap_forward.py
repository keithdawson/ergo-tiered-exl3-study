"""Overnight Job 1 Stage C: Fast Split-at-L40 Forward across 8 matched profiles with dual-ref
scoring KL(shipped || arm) & KL(fresh_44 || arm) + 10,000-draw paired source-group bootstrap.

Runs L0..L39 ONCE (single baseline stream), broadcasts exact fp32 hidden states to all 8 profile
slots at L40, then runs L40..L63 across all 8 profiles with CPU-staged per-profile swaps.

Profiles:
  0: shipped         (HBP 3.25 native 4/4)
  1: repeat          (HBP 3.25 exact-repeat drift check)
  2: fresh_44        (all 256 fresh-encoded 4/4, 8,192 MiB)
  3: uniform_33      (256 x 3/3, 6,144 MiB)
  4: three_bucket_64 (64 x 2/2 + 128 x 3/3 + 64 x 4/4, 6,144 MiB)
  5: three_bucket_96 (96 x 2/2 + 64 x 3/3 + 96 x 4/4, 6,144 MiB)
  6: two_bucket_128  (128 x 2/2 + 128 x 4/4, 6,144 MiB)
  7: asym_43         (96 x 2/2 + 128 x 4/3 + 32 x 4/4, 6,144 MiB)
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

BASE = ROOT / "runs/gemini-l40-bitswap"
MAT = BASE / "matrices"
OUT = BASE / "forward"
SPLIT_LAYER = 40
PROFILES = [
    "shipped",
    "repeat",
    "fresh_44",
    "uniform_33",
    "three_bucket_64",
    "three_bucket_96",
    "two_bucket_128",
    "asym_43",
]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_inputs():
    panel, N = selection()
    selected = read(ROOT / "runs/depth-a/design.json")
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    plan = read(BASE / "plan.json")
    paths = {}
    for e in range(256):
        st = read(MAT / f"l40e{e:03d}.json")
        assert st["complete"] and st["layer"] == 40 and st["expert"] == e
        for fn, h in st["sha"].items():
            assert sha256(MAT / fn) == h
            paths[fn] = h
    # Build per-arm per-expert tag lookup
    arm_tag = {}
    for arm_name, buckets in plan["arms"].items():
        m = {}
        for tag, exps in buckets.items():
            for e in exps:
                m[e] = tag
        assert len(m) == 256
        arm_tag[arm_name] = m

    design = dict(
        panel=selected["panel"],
        profiles=PROFILES,
        split_layer=SPLIT_LAYER,
        N=N,
        matrices=paths,
        plan=plan,
        code={
            p.name: sha256(p)
            for p in [Path(__file__), Path(rp.__file__), Path(__file__).with_name("kl_depth_probe.py")]
        },
    )
    return panel, N, arm_tag, design


def load_pair_cpu(e: int, up_tag: str, dn_tag: str, base_exp: dict) -> dict:
    changed = base_exp.copy()
    for proj, tag in (("up_proj", up_tag), ("down_proj", dn_tag)):
        t = load_file(str(MAT / f"l40e{e:03d}-{tag}.safetensors"), device="cpu")
        k = int(tag[1])
        assert "mul1" in t and t["trellis"].shape[-1] == 16 * k
        changed[proj] = tuple(t[s] for s in ("trellis", "suh", "svh"))
    return changed


def variants_for_l40_cpu(layer, arm_tag: dict):
    """Stage all L40 variants on CPU; only active profile moves to GPU (peak VRAM <= baseline)."""
    out = {}
    tag_to_files = {
        "u2d2": ("u2", "d2"),
        "u3d3": ("u3", "d3"),
        "u4d3": ("u4", "d3u4"),
        "u4d4": ("u4", "d4"),
    }
    for e in range(256):
        ship_gpu = layer.experts[e]
        ship_cpu = ship_gpu.copy()
        for proj in ("up_proj", "down_proj"):
            ship_cpu[proj] = tuple(t.cpu() for t in ship_gpu[proj])
        layer.experts[e] = ship_cpu

        needed_tags = {"u4d4"} | {arm_tag[a][e] for a in arm_tag}
        loaded = {tg: load_pair_cpu(e, *tag_to_files[tg], ship_cpu) for tg in needed_tags}
        prof_map = {
            "shipped": ship_cpu,
            "repeat": ship_cpu,
            "fresh_44": loaded["u4d4"],
        }
        for a in arm_tag:
            prof_map[a] = loaded[arm_tag[a][e]]
        out[e] = prof_map
    torch.cuda.empty_cache()
    return out


def activate_profile(layer, variants: dict, profile: str) -> None:
    if not variants:
        return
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
    # Key pairwise contrasts vs uniform_33 (3) and between bucket strategies
    contrasts = [
        ("tb64_minus_u33", 4, 3),
        ("tb96_minus_u33", 5, 3),
        ("two128_minus_u33", 6, 3),
        ("asym43_minus_u33", 7, 3),
        ("tb96_minus_tb64", 5, 4),
        ("two128_minus_tb64", 6, 4),
        ("two128_minus_tb96", 6, 5),
        ("asym43_minus_tb64", 7, 4),
        ("asym43_minus_tb96", 7, 5),
        ("asym43_minus_two128", 7, 6),
        ("fresh_minus_ship", 2, 0),
    ]

    paired = {"by_group": {}}
    for sc_name, p_ix, f_ix in scopes:
        x = metrics[:, :, p_ix][:, :, :, f_ix].sum((2, 3))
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
    rp.log("completed L40 bit-swap dual-ref scoring", out)


@torch.no_grad()
def main() -> None:
    panel, N, arm_tag, design = load_inputs()
    group = rp.plan_chunks(panel, 65536, 8192)
    max_chunk = max(p["z"] - p["a"] for p in group)

    # Single-stream layout for L0..L39
    rows_1, n_1 = layout(panel, ["shipped"])
    assert n_1 == N
    plans_1 = [dict(rows=p["rows"], batches=[[r] for r in p["rows"]], profile="shipped", a=p["a"], z=p["z"]) for p in group]

    # Multi-stream layout for L40..L63
    rows_m, n_m = layout(panel, PROFILES)
    plans_m = []
    for j, profile in enumerate(PROFILES):
        for p in group:
            ix = [j * len(panel) + r for r in p["rows"]]
            plans_m.append(
                dict(rows=ix, batches=[[r] for r in ix], profile=profile, a=j * N + p["a"], z=j * N + p["z"])
            )

    config = AutoConfig.from_pretrained(str(pack))
    config._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT / "design.json"
    progress = OUT / "progress.json"
    files_1 = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/state")) / f"gemini-l40-bitswap-pre.{ext}" for ext in ("a", "b")]
    files_m = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/state")) / f"gemini-l40-bitswap.{ext}" for ext in ("a", "b")]

    if marker.exists():
        assert read(marker) == design
    else:
        assert not progress.exists() and not any(f.exists() for f in files_1 + files_m)
        save(marker, design)

    state = read(progress) if progress.exists() else dict(layer=-1, chunks_done=[], embedded=False, broadcast=False)
    masks = SmallCache(config)

    # Phase 1: Single-stream prefix L0..L39
    if not state.get("broadcast"):
        states_1 = [rp.StateFile(f, n_1, max_chunk) for f in files_1]
        if not state.get("embedded"):
            off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
            assert dt == "F32"
            emb = np.memmap(pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape))
            for p in group:
                ix, inv = np.unique(np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True)
                states_1[0].write_host(p["a"], emb[ix][inv])
            states_1[0].sync()
            del emb
            state["embedded"] = True
            save(progress, state)

        for l in range(state["layer"] + 1, SPLIT_LAYER):
            start = time.monotonic()
            layer = rp.Layer(config, l, pack / f"layer-{l:03d}.safetensors")

            def compute_1(i, p, h):
                rp.attention_half(layer, masks, h, rows_1, p, p["a"])
                rp.ffn_half(layer, h)
                if not torch.isfinite(h).all():
                    raise ValueError((l, i))

            def commit_1(i):
                state["chunks_done"].append(i)
                save(progress, state)

            process_chunks(
                plans_1,
                state["chunks_done"],
                states_1[l % 2],
                states_1[(l + 1) % 2],
                compute_1,
                [],
                commit_1,
                release=torch.cuda.empty_cache,
            )
            state.update(layer=l, chunks_done=[])
            save(progress, state)
            rp.log("prefix layer", l, "seconds", round(time.monotonic() - start, 1))
            del layer
            masks.cache.clear()
            torch.cuda.empty_cache()

        # Broadcast single-stream L39 output (in states_1[SPLIT_LAYER % 2]) into all 8 profile slots!
        rp.log("broadcasting L40 input state to", len(PROFILES), "profiles...")
        states_m = [rp.StateFile(f, n_m, max_chunk) for f in files_m]
        src_sf = states_1[SPLIT_LAYER % 2]
        dst_sf = states_m[SPLIT_LAYER % 2]
        for p in group:
            a, z = p["a"], p["z"]
            src_sf.prefetch(a, z)
            chunk = src_sf.np[: z - a].copy()
            for j in range(len(PROFILES)):
                dst_sf.write_host(j * N + a, chunk)
            del chunk
        dst_sf.sync()
        for s in states_1:
            s.f.close()
        for f in files_1:
            if f.exists():
                f.unlink()
        state["broadcast"] = True
        save(progress, state)
        rp.log("broadcast complete; deleted pre-split state files.")
    else:
        states_m = [rp.StateFile(f, n_m, max_chunk) for f in files_m]

    # Phase 2: 8-profile split from L40..L63
    for l in range(max(state["layer"] + 1, SPLIT_LAYER), 64):
        start = time.monotonic()
        layer = rp.Layer(config, l, pack / f"layer-{l:03d}.safetensors")
        variants = variants_for_l40_cpu(layer, arm_tag) if l == SPLIT_LAYER else {}
        active_prof = [None]

        def compute_m(i, p, h):
            if variants and p["profile"] != active_prof[0]:
                activate_profile(layer, variants, p["profile"])
                active_prof[0] = p["profile"]
            rp.attention_half(layer, masks, h, rows_m, p, p["a"])
            result = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if result is not None:
                path = OUT / f"route-{l:02d}-{i:02d}.npy"
                with path.open("wb") as f:
                    np.save(f, result[0])
                    f.flush()
                    os.fsync(f.fileno())

        def commit_m(i):
            state["chunks_done"].append(i)
            save(progress, state)

        process_chunks(
            plans_m,
            state["chunks_done"],
            states_m[l % 2],
            states_m[(l + 1) % 2],
            compute_m,
            [],
            commit_m,
            release=torch.cuda.empty_cache,
        )
        idx = np.concatenate(
            [np.load(OUT / f"route-{l:02d}-{i:02d}.npy") for i in range(len(plans_m))]
        ).reshape(len(PROFILES), N, 8)
        ov_ship = {
            PROFILES[j]: float((idx[0, :, :, None] == idx[j, :, None, :]).any(-1).mean())
            for j in range(len(PROFILES))
        }
        ov_fresh = {
            PROFILES[j]: float((idx[2, :, :, None] == idx[j, :, None, :]).any(-1).mean())
            for j in range(len(PROFILES))
        }
        save(OUT / f"overlap-{l:02d}.json", {"vs_shipped": ov_ship, "vs_fresh_44": ov_fresh})
        # Clean raw route npy files immediately after computing overlap to keep disk lean
        for i in range(len(plans_m)):
            (OUT / f"route-{l:02d}-{i:02d}.npy").unlink(missing_ok=True)
        rp.log("layer", l, "sec", round(time.monotonic() - start, 1), "ov_fresh", {k: round(v, 5) for k, v in ov_fresh.items()})

        state.update(layer=l, chunks_done=[])
        save(progress, state)
        del variants, layer
        masks.cache.clear()
        torch.cuda.empty_cache()

    for s in states_m:
        s.f.close()
    score_dual_ref(files_m[0], OUT, panel, N, PROFILES)
    for f in files_m:
        if f.exists():
            f.unlink()


if __name__ == "__main__":
    main()
