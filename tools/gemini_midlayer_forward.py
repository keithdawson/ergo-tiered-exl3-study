"""Stage 3C: Split-at-L24 Forward across 8 matched profiles scored directly against TRUE BF16 teacher!
Tests:
  1. Mid-layer L16-31 demotion cascade (cold-64 vs cold-96 vs cold-144 -> 2/2 in BOTH L24 & L28)
  2. Whole-layer L28 3/4 -> 4/3 zero-byte flip end-to-end against BF16 teacher KL!

Profiles:
  0: shipped         (HBP 3.25 native)
  1: repeat          (HBP 3.25 exact-repeat drift check)
  2: fresh_native    (L24 cold144 fresh 3/3 + L28 all-256 fresh 3/4)
  3: l28_flip_43     (L24 cold144 fresh 3/3 + L28 all-256 flipped 4/3, SAME BYTES!)
  4: mid_d64_native  (L24 cold64 -> 2/2 + L28 cold64 -> 2/2, rest 3/4)
  5: mid_d96_native  (L24 cold96 -> 2/2 + L28 cold96 -> 2/2, rest 3/4)
  6: mid_d144_native (L24 cold144 -> 2/2 + L28 cold144 -> 2/2, rest 3/4 — tests max L16-31 envelope!)
  7: mid_d96_flip43  (L24 cold96 -> 2/2 + L28 cold96 -> 2/2, rest 160 L28 flipped 4/3!)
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

BASE = ROOT / "runs/gemini-midlayer-l24-l28"
MAT = BASE / "matrices"
OUT = BASE / "forward"
SPLIT_LAYER = 24
TRACK_OVERLAP = {25, 29, 32, 40, 60}
PROFILES = [
    "shipped",
    "repeat",
    "fresh_native",
    "l28_flip_43",
    "mid_d64_native",
    "mid_d96_native",
    "mid_d144_native",
    "mid_d96_flip43",
]
CONTRASTS = [
    ("flip43_minus_fresh", 3, 2),
    ("d96flip43_minus_d96nat", 7, 5),
    ("d64_minus_fresh", 4, 2),
    ("d96_minus_fresh", 5, 2),
    ("d144_minus_fresh", 6, 2),
    ("d96_minus_d64", 5, 4),
    ("d144_minus_d96", 6, 5),
    ("d144_minus_d64", 6, 4),
    ("d96flip43_minus_fresh", 7, 2),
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
    plan = read(BASE / "plan.json")
    paths = {}
    for ls in ("24", "28"):
        l = int(ls)
        for e in plan["layers"][ls]["union"]:
            st = read(MAT / f"l{l:02d}e{e:03d}.json")
            assert st["complete"] and st["layer"] == l and st["expert"] == e
            for fn, h in st["sha"].items():
                assert sha256(MAT / fn) == h
                paths[fn] = h
    design = dict(panel=selected["panel"], profiles=PROFILES, split_layer=SPLIT_LAYER, N=N, matrices=paths)
    return panel, N, plan, design


def load_pair_cpu(l: int, e: int, up_tag: str, dn_tag: str, base_exp: dict) -> dict:
    changed = base_exp.copy()
    for proj, tag in (("up_proj", up_tag), ("down_proj", dn_tag)):
        t = load_file(str(MAT / f"l{l:02d}e{e:03d}-{tag}.safetensors"), device="cpu")
        k = int(tag[1])
        assert "mul1" in t and t["trellis"].shape[-1] == 16 * k
        changed[proj] = tuple(t[s] for s in ("trellis", "suh", "svh"))
    return changed


def variants_for_cpu(layer, l: int, plan: dict):
    if str(l) not in plan["layers"]:
        return {}
    info = plan["layers"][str(l)]
    c64, c96, c144 = set(info["cold64"]), set(info["cold96"]), set(info["cold144"])
    out = {}
    for e in info["union"]:
        ship_gpu = layer.experts[e]
        ship_cpu = ship_gpu.copy()
        for proj in ("up_proj", "down_proj"):
            ship_cpu[proj] = tuple(t.cpu() for t in ship_gpu[proj])
        layer.experts[e] = ship_cpu

        if l == 24:
            nat = load_pair_cpu(24, e, "u3", "d3", ship_cpu)
            low2 = load_pair_cpu(24, e, "u2", "d2", ship_cpu)
            out[e] = {
                "shipped": ship_cpu,
                "repeat": ship_cpu,
                "fresh_native": nat,
                "l28_flip_43": nat,
                "mid_d64_native": low2 if e in c64 else nat,
                "mid_d96_native": low2 if e in c96 else nat,
                "mid_d144_native": low2 if e in c144 else nat,
                "mid_d96_flip43": low2 if e in c96 else nat,
            }
        else:
            nat = load_pair_cpu(28, e, "u3", "d4", ship_cpu)
            flip43 = load_pair_cpu(28, e, "u4", "d3u4", ship_cpu)
            low2 = load_pair_cpu(28, e, "u2", "d2", ship_cpu) if e in c144 else None
            out[e] = {
                "shipped": ship_cpu,
                "repeat": ship_cpu,
                "fresh_native": nat,
                "l28_flip_43": flip43,
                "mid_d64_native": low2 if e in c64 else nat,
                "mid_d96_native": low2 if e in c96 else nat,
                "mid_d144_native": low2 if e in c144 else nat,
                "mid_d96_flip43": low2 if e in c96 else flip43,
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
    panel, N, plan, design = load_inputs()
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
    files_1 = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-midlayer-pre.{ext}" for ext in ("a", "b")]
    files_m = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-midlayer.{ext}" for ext in ("a", "b")]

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
        variants = variants_for_cpu(layer, l, plan)
        active_prof = [None]
        track = l in TRACK_OVERLAP
        def compute_m(i, p, h):
            if variants and p["profile"] != active_prof[0]:
                activate_profile(layer, variants, p["profile"])
                active_prof[0] = p["profile"]
            rp.attention_half(layer, masks, h, rows_m, p, p["a"])
            res = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if track and res is not None:
                path = OUT / f"route-{l:02d}-{i:02d}.npy"
                with path.open("wb") as f:
                    np.save(f, res[0])
                    f.flush()
                    os.fsync(f.fileno())
        process_chunks(plans_m, state["chunks_done"], states_m[l % 2], states_m[(l + 1) % 2], compute_m, [], lambda i: (state["chunks_done"].append(i), save(progress, state)), release=torch.cuda.empty_cache)
        if track:
            idx = np.concatenate([np.load(OUT / f"route-{l:02d}-{i:02d}.npy") for i in range(len(plans_m))]).reshape(len(PROFILES), N, 8)
            ov_fresh = {PROFILES[j]: float((idx[2, :, :, None] == idx[j, :, None, :]).any(-1).mean()) for j in range(len(PROFILES))}
            ov_ship = {PROFILES[j]: float((idx[0, :, :, None] == idx[j, :, None, :]).any(-1).mean()) for j in range(len(PROFILES))}
            save(OUT / f"overlap-{l:02d}.json", {"vs_shipped": ov_ship, "vs_fresh_native": ov_fresh})
            for i in range(len(plans_m)):
                (OUT / f"route-{l:02d}-{i:02d}.npy").unlink(missing_ok=True)
            rp.log("layer", l, "sec", round(time.monotonic() - start, 1), "ov_fresh", {k: round(v, 5) for k, v in ov_fresh.items()})
        else:
            rp.log("layer", l, "sec", round(time.monotonic() - start, 1))
        state.update(layer=l, chunks_done=[])
        save(progress, state)
        del variants, layer; masks.cache.clear(); torch.cuda.empty_cache()

    for s in states_m: s.f.close()
    score_against_bf16_teacher(files_m[0], OUT, panel, N, PROFILES, CONTRASTS)
    for f in files_m: f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
