"""Freeze the cross-layer allocations from fit only. Stage missing BF16 tensors into a dedicated scratch directory."""
import os

import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors

root = Path(__file__).resolve().parents[1]
out = root / "runs/cross-290"
pilot = Path(os.environ.get("ERGO_PILOT_STORE", "./scratch/ergo-pilot-192"))
tmp = Path(os.environ.get("ERGO_CROSS_TMP", "./scratch/ergo-cross290-temp"))


def key(l, e):
    return f"l{l:02}e{e:03}"


def file(l, e):
    old = pilot / f"layer-{l:02}/expert-{e:03}.safetensors"
    return old if old.exists() else tmp / (key(l, e) + ".safetensors")


def save(p, x):
    t = p.with_suffix(".partial")
    t.write_bytes(json.dumps(x, indent=1).encode())
    t.replace(p)


def main():
    import pilot_placement as p

    out.mkdir(exist_ok=True)
    z = np.load(root / "runs/ep4-replay/2.9.npz")
    plan = {}
    for l in [1, 40]:
        lo = np.argsort(p.score[l - 1] + p.guard[l - 1] * 2, kind="stable")
        table = {
            name: sorted(lo[:n].tolist())
            for name, n in zip(
                ("less_early", "middle", "more_early"), ([80, 160, 240] if l == 1 else [72, 52, 32])
            )
        }
        assert table["more_early"] == np.flatnonzero(z["u"][l - 1] + z["d"][l - 1] == 4).tolist()
        assert not p.guard[l - 1, lo[: max(map(len, table.values()))]].any()
        plan[str(l)] = table
    for name in plan["1"]:
        assert len(plan["1"][name]) + 4 * len(plan["40"][name]) == 368
    fp = out / "plan.json"
    if fp.exists():
        assert json.loads(fp.read_text()) == plan
    else:
        save(fp, plan)
    targets = [(l, e) for l in (1, 40) for e in sorted(set().union(*plan[str(l)].values()))]
    todo = [(l, e) for l, e in targets if not file(l, e).exists()]
    print(
        "Missing tensors GB",
        sum(1 if l == 1 else 2 for l, e in todo) * 2**26 / 1e9,
        len(todo),
        flush=True,
    )
    if "--fetch" not in sys.argv:
        return
    tmp.mkdir(exist_ok=True, parents=True)
    src = Bf16Source(tmp / "cache", chunk_mib=16, workers=4)
    old = {
        pilot / m["file"]: m["sha256"]
        for m in map(json.loads, (pilot / "manifest.jsonl").read_text().splitlines())
    }
    with ThreadPoolExecutor(4) as pool:
        for l, e in targets:
            dest = file(l, e)
            checksum = out / (key(l, e) + ".sha256")
            if dest in old:
                sha = old[dest]
            elif dest.exists() and checksum.exists():
                sha = checksum.read_text()
            else:
                tensors = []
                for name, dt, a, b, shape in src.expert_spans(l, e):
                    if name != "down_proj" and not (l == 40 and name == "up_proj"):
                        continue
                    assert dt == "BF16" and b - a == 2**26
                    shard = src.shard_of(f"layers.{l}.feed_forward.{name}")
                    tensors.append((name, dt, shape, bytes(src.read_span(shard, a, b, pool))))
                assert len(tensors) == (1 if l == 1 else 2)
                sha = write_safetensors(dest, tensors, dict(layer=l, expert=e, revision=REV))
            with dest.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha
            checksum.write_text(sha)
            print("verified", l, e, flush=True)


if __name__ == "__main__":
    main()
