"""Fixed packed-byte test of inter-layer reallocations. Only L1 and L40 differ from HBP."""

from pathlib import Path
import sys, json, hashlib, time, os
import numpy as np
import torch
from safetensors.torch import load_file
from kl_depth_probe import (
    rp,
    save,
    layout,
    selection,
    pack,
    ROOT,
    SmallCache,
    process_chunks,
    score,
    AutoConfig,
)

out = ROOT / "runs/cross-forward"
mat = ROOT / "runs/cross-290"
profiles = ["baseline", "less_early", "middle", "more_early"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def signature(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    panel, N = selection()
    selected = read(ROOT / "runs/depth-a/design.json")
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    allocation = read(mat / "plan.json")
    assert set(allocation) == {"1", "40"}
    keys = {}
    paths = {}
    for tag in profiles[1:]:
        assert len(allocation["1"][tag]) + 4 * len(allocation["40"][tag]) == 368
    for l in [1, 40]:
        keys[l] = sorted(set().union(*allocation[str(l)].values()))
        for e in keys[l]:
            stats = read(mat / f"l{l:02d}e{e:03d}.json")
            assert stats["expert"] == e and stats["layer"] == l
            for name, h in stats["sha"].items():
                assert signature(mat / name) == h
                paths[name] = h
    assert len(paths) == 384
    return (
        panel,
        N,
        keys,
        dict(
            panel=selected["panel"],
            profiles=profiles,
            N=N,
            matrices=paths,
            allocation=allocation,
            code={
                p.name: signature(p)
                for p in [
                    Path(__file__),
                    Path(rp.__file__),
                    Path(__file__).with_name("kl_depth_probe.py"),
                ]
            },
        ),
    )


def variants_for(layer, l, keys, allocation):
    variants = {}
    for e in keys.get(l, []):
        original = layer.experts[e]
        changed = original.copy()
        for proj in ["down_proj"] if l == 1 else ["up_proj", "down_proj"]:
            tensors = load_file(str(mat / f"l{l:02d}e{e:03d}-{proj}.safetensors"), device="cuda:0")
            assert "mul1" in tensors and tensors["trellis"].shape[-1] == 32
            changed[proj] = tuple(tensors[s] for s in ("trellis", "suh", "svh"))
        variants[e] = {
            tag: changed if e in allocation[str(l)].get(tag, []) else original for tag in profiles
        }
    return variants


@torch.no_grad()
def main():
    panel, N, keys, design = inputs()
    rows, n = layout(panel, profiles)
    # Build plans once and translate offsets; no profile shares a matmul with another profile.
    group = rp.plan_chunks(panel, 65536, 8192)
    plans = []
    for j, profile in enumerate(profiles):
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
    torch.cuda.set_per_process_memory_fraction(0.8)
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(exist_ok=True)
    marker = out / "design.json"
    progress = out / "progress.json"
    files = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/route-state")) / ("cross-forward." + ext) for ext in ("a", "b")]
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
        emb = np.memmap(
            pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape)
        )
        for p in group:
            ix, inv = np.unique(
                np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True
            )
            vals = emb[ix][inv]
            for j in range(len(profiles)):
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
        variants = variants_for(layer, l, keys, design["allocation"])

        def compute(i, p, h):
            for e, values in variants.items():
                layer.experts[e] = values[p["profile"]]
            rp.attention_half(layer, masks, h, rows, p, p["a"])
            result = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if result is not None:
                # Preserve router IDs for diagnostics. Only aggregate comparisons leave this directory.
                path = out / f"route-{l:02d}-{i:02d}.npy"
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
                [np.load(out / f"route-{l:02d}-{i:02d}.npy") for i in range(len(plans))]
            ).reshape(len(profiles), N, 8)
            overlaps = {}
            for j, profile in enumerate(profiles):
                overlaps[profile] = float((idx[0, :, :, None] == idx[j, :, None, :]).any(-1).mean())
            save(out / f"overlap-{l:02d}.json", overlaps)
            rp.log("overlap", overlaps)
        state.update(layer=l, chunks_done=[])
        save(progress, state)
        del variants, layer
        masks.cache.clear()
        torch.cuda.empty_cache()
    for s in states:
        s.f.close()
    score(files[0], out, panel, N, profiles)


if __name__ == "__main__":
    main()
