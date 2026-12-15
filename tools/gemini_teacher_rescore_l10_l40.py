"""Stage 1B: Combined Exp 3 + Hawk A/B/C True BF16-Teacher Rescore (8 profiles, split at L10,
reusing all 896 clean v2 matrices in runs/gemini-l10-l40-v2/matrices/ — ZERO downloads, ZERO encoding!).

Profiles:
  0: shipped
  1: repeat
  2: fresh_native
  3: exp3_bal_64_64      (1,536 MiB saved)
  4: exp3_fix_128_32     (1,536 MiB saved)
  5: hawk_A_160_32       (1,792 MiB saved)
  6: hawk_B_128_48       (1,792 MiB saved)
  7: hawk_C_128_48_tool  (1,792 MiB saved)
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
from safetensors.torch import load_file
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kl_depth_probe import SmallCache, layout, pack, process_chunks, rp, save, selection
from gemini_bf16_scorer import score_against_bf16_teacher

MAT = ROOT / "runs/gemini-l10-l40-v2/matrices"
OUT = ROOT / "runs/gemini-bf16-rescore/l10-l40-combined"
SPLIT_LAYER = 10
PROFILES = [
    "shipped",
    "repeat",
    "fresh_native",
    "exp3_bal_64_64",
    "exp3_fix_128_32",
    "hawk_A_160_32",
    "hawk_B_128_48",
    "hawk_C_128_48_tool",
]
CONTRASTS = [
    ("exp3_fix_minus_bal", 4, 3),
    ("hawk_B_minus_A", 6, 5),
    ("hawk_C_minus_A", 7, 5),
    ("hawk_C_minus_B", 7, 6),
    ("exp3_bal_minus_fresh", 3, 2),
    ("exp3_fix_minus_fresh", 4, 2),
    ("hawk_A_minus_fresh", 5, 2),
    ("hawk_B_minus_fresh", 6, 2),
    ("hawk_C_minus_fresh", 7, 2),
    ("fresh_minus_ship", 2, 0),
]


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_inputs():
    panel, N = selection()
    selected = read(ROOT / "runs/depth-a/design.json")
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    p_exp3 = read(ROOT / "runs/gemini-l10-l40-v2/plan.json")
    p_hawk = read(ROOT / "runs/hawk-abc-plan/plan_abc.json")
    assert p_exp3["union"] == p_hawk["union"]
    union = {10: p_exp3["union"]["10"], 40: p_exp3["union"]["40"]}
    alloc = {}
    for l in (10, 40):
        ls = str(l)
        alloc[l] = {
            "exp3_bal_64_64": set(p_exp3["layers"][ls]["balanced"]),
            "exp3_fix_128_32": set(p_exp3["layers"][ls]["fixed_128"]),
            "hawk_A_160_32": set(p_hawk["layers"][ls]["A_cap160"]),
            "hawk_B_128_48": set(p_hawk["layers"][ls]["B_split"]),
            "hawk_C_128_48_tool": set(p_hawk["layers"][ls]["C_tool"]),
        }
    paths = {}
    for l in (10, 40):
        for e in union[l]:
            st = read(MAT / f"l{l:02d}e{e:03d}.json")
            assert st["complete"] and st["layer"] == l and st["expert"] == e
            for fn, h in st["sha"].items():
                assert sha256(MAT / fn) == h
                paths[fn] = h
    assert len(paths) == 224 * 4
    design = dict(panel=selected["panel"], profiles=PROFILES, split_layer=SPLIT_LAYER, N=N, matrices=paths)
    return panel, N, union, alloc, design


def load_pair_cpu(l: int, e: int, k: int, base_exp: dict) -> dict:
    changed = base_exp.copy()
    for proj, tag in (("up_proj", f"u{k}"), ("down_proj", f"d{k}")):
        t = load_file(str(MAT / f"l{l:02d}e{e:03d}-{tag}.safetensors"), device="cpu")
        assert "mul1" in t and t["trellis"].shape[-1] == 16 * k
        changed[proj] = tuple(t[s] for s in ("trellis", "suh", "svh"))
    return changed


def variants_for_cpu(layer, l: int, union: dict, alloc: dict):
    if l not in union:
        return {}
    nat_k = 3 if l == 10 else 4
    out = {}
    for e in union[l]:
        ship_gpu = layer.experts[e]
        ship_cpu = ship_gpu.copy()
        for proj in ("up_proj", "down_proj"):
            ship_cpu[proj] = tuple(t.cpu() for t in ship_gpu[proj])
        layer.experts[e] = ship_cpu
        fresh = load_pair_cpu(l, e, nat_k, ship_cpu)
        low2 = load_pair_cpu(l, e, 2, ship_cpu)
        out[e] = {
            "shipped": ship_cpu,
            "repeat": ship_cpu,
            "fresh_native": fresh,
            **{arm: (low2 if e in alloc[l][arm] else fresh) for arm in alloc[l]},
        }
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
def main() -> None:
    panel, N, union, alloc, design = load_inputs()
    group = rp.plan_chunks(panel, 65536, 8192)
    max_chunk = max(p["z"] - p["a"] for p in group)

    rows_1, n_1 = layout(panel, ["shipped"])
    plans_1 = [dict(rows=p["rows"], batches=[[r] for r in p["rows"]], profile="shipped", a=p["a"], z=p["z"]) for p in group]

    rows_m, n_m = layout(panel, PROFILES)
    plans_m = []
    for j, profile in enumerate(PROFILES):
        for p in group:
            ix = [j * len(panel) + r for r in p["rows"]]
            plans_m.append(dict(rows=ix, batches=[[r] for r in ix], profile=profile, a=j * N + p["a"], z=j * N + p["z"]))

    config = AutoConfig.from_pretrained(str(pack))
    config._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT / "design.json"
    progress = OUT / "progress.json"
    files_1 = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-bf16-l10l40-pre.{ext}" for ext in ("a", "b")]
    files_m = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-bf16-l10l40.{ext}" for ext in ("a", "b")]

    if marker.exists():
        assert read(marker) == design
    else:
        assert not progress.exists() and not any(f.exists() for f in files_1 + files_m)
        save(marker, design)

    state = read(progress) if progress.exists() else dict(layer=-1, chunks_done=[], embedded=False, broadcast=False)
    masks = SmallCache(config)

    if not state.get("broadcast"):
        states_1 = [rp.StateFile(f, n_1, max_chunk) for f in files_1]
        if not state.get("embedded"):
            off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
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
            process_chunks(plans_1, state["chunks_done"], states_1[l % 2], states_1[(l + 1) % 2], compute_1, [], lambda i: (state["chunks_done"].append(i), save(progress, state)), release=torch.cuda.empty_cache)
            state.update(layer=l, chunks_done=[])
            save(progress, state)
            rp.log("prefix layer", l, "sec", round(time.monotonic() - start, 1))
            del layer; masks.cache.clear(); torch.cuda.empty_cache()

        states_m = [rp.StateFile(f, n_m, max_chunk) for f in files_m]
        src_sf, dst_sf = states_1[SPLIT_LAYER % 2], states_m[SPLIT_LAYER % 2]
        for p in group:
            a, z = p["a"], p["z"]
            src_sf.prefetch(a, z)
            chunk = src_sf.np[: z - a].copy()
            for j in range(len(PROFILES)):
                dst_sf.write_host(j * N + a, chunk)
            del chunk
        dst_sf.sync()
        for s in states_1: s.f.close()
        for f in files_1: f.unlink(missing_ok=True)
        state["broadcast"] = True
        save(progress, state)
    else:
        states_m = [rp.StateFile(f, n_m, max_chunk) for f in files_m]

    for l in range(max(state["layer"] + 1, SPLIT_LAYER), 64):
        start = time.monotonic()
        layer = rp.Layer(config, l, pack / f"layer-{l:03d}.safetensors")
        variants = variants_for_cpu(layer, l, union, alloc)
        active_prof = [None]
        def compute_m(i, p, h):
            if variants and p["profile"] != active_prof[0]:
                activate_profile(layer, variants, p["profile"])
                active_prof[0] = p["profile"]
            rp.attention_half(layer, masks, h, rows_m, p, p["a"])
            rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
        process_chunks(plans_m, state["chunks_done"], states_m[l % 2], states_m[(l + 1) % 2], compute_m, [], lambda i: (state["chunks_done"].append(i), save(progress, state)), release=torch.cuda.empty_cache)
        state.update(layer=l, chunks_done=[])
        save(progress, state)
        rp.log("layer", l, "sec", round(time.monotonic() - start, 1))
        del variants, layer; masks.cache.clear(); torch.cuda.empty_cache()

    for s in states_m: s.f.close()
    score_against_bf16_teacher(files_m[0], OUT, panel, N, PROFILES, CONTRASTS)
    for f in files_m: f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
