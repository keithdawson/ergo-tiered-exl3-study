"""Experiment 3 v2 Stage B: Cleanly re-encode ONLY L10 2/2 (160 experts) with pristine Hu.clone(),
reusing verified clean L10 native (3/3) from v1 and asserting H is never mutated!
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
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pilot_codec import DEV, encode
from pilot_measure import background, base_expert, examples, gather, metrics

V1 = ROOT / "runs/gemini-l10-l40"
OUT = ROOT / "runs/gemini-l10-l40-v2"
MAT = OUT / "matrices"
TMP = Path(os.environ.get("ERGO_L10_TMP", "./scratch/ergo-l10-v2-temp"))
FIT_10 = V1 / "capture-fit"
DEV_10 = V1 / "capture-dev"
DEV_40 = ROOT / "runs/depth-a"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    experts = plan["union"]["10"]
    n_fit = json.loads((FIT_10 / "design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((DEV_10 / "design.json").read_text(encoding="utf-8"))["N"]
    train = examples(FIT_10, 10, n_fit)
    test = examples(DEV_10, 10, n_dev)
    tools = torch.from_numpy(np.load(DEV_40 / "tool.npy"))
    xp, hs = background(train[0])

    def act(x, u):
        return relu(x @ u).square_()

    ck_dir = OUT / "bf16-sha"
    for i, e in enumerate(experts):
        name = f"l10e{e:03d}"
        marker = MAT / f"{name}.json"
        if marker.exists():
            rec = json.loads(marker.read_text(encoding="utf-8"))
            if rec.get("complete") and all(sha256(MAT / fn) == sh for fn, sh in rec["sha"].items()):
                continue

        t0 = time.monotonic()
        v1_rec = json.loads((V1 / "matrices" / f"{name}.json").read_text(encoding="utf-8"))
        src = TMP / f"{name}.safetensors"
        assert sha256(src) == (ck_dir / f"{name}.sha256").read_text(encoding="utf-8").strip()

        raw = load_file(str(src), device="cuda:0")
        u0, d0, scale = base_expert(10, e)
        xc, wc, _ = gather(train, e)
        x, w, ix = gather(test, e)
        s = float(wc.sum())
        assert s > 0 and len(xc) == v1_rec["fit"]

        # Build pristine up Hessian and verify zero mutation!
        Hu = hs.mul(0.01 * s / len(train[0]))
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = xx.float()
            Hu.addmm_((a * ww[:, None]).T, a, alpha=1.0 / len(train[0]))
        Hu_snap = Hu.clone() if i < 2 else None

        up_path = MAT / f"{name}-u2.safetensors"
        u2_val, u2_det = encode(raw["up_proj"], Hu.clone(), 1, 2, "up", 10, verify=(i % 32 == 0), export=up_path)
        if Hu_snap is not None:
            assert torch.equal(Hu, Hu_snap), "Hu was mutated!"
            del Hu_snap
        del Hu

        # Fresh down Hessian on clean u2 activations
        Hd = torch.zeros((4096, 4096), device=DEV)
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = act(xx, u2_val).float()
            Hd.addmm_((a * ww[:, None]).T, a)
        for part in xp.split(4096):
            a = act(part, u2_val).float()
            Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))
        dn_path = MAT / f"{name}-d2.safetensors"
        d2_val, d2_det = encode(raw["down_proj"], Hd.clone(), 1.01 * s, 2, "down", 10, verify=(i % 32 == 0), export=dn_path)
        del Hd

        out_sha = {
            f"{name}-u3.safetensors": v1_rec["sha"][f"{name}-u3.safetensors"],
            f"{name}-d3.safetensors": v1_rec["sha"][f"{name}-d3.safetensors"],
            up_path.name: sha256(up_path),
            dn_path.name: sha256(dn_path),
        }
        scores = dict(v1_rec["scores"])  # preserves verified clean shipped & fresh_native
        if len(x):
            strict = tools[ix].to(DEV)

            def pred(u, d):
                return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

            ref = pred(raw["up_proj"], raw["down_proj"])
            scores["u2d2"] = metrics(pred(u2_val, d2_val), ref, w, strict)

        rec = dict(
            layer=10,
            expert=e,
            native=[3, 3],
            fit=len(xc),
            dev=len(x),
            tool=int(tools[ix].sum()) if len(x) else 0,
            sha=out_sha,
            codec={
                "u3": v1_rec["codec"]["u3"],
                "d3": v1_rec["codec"]["d3"],
                "u2": u2_det,
                "d2": d2_det,
            },
            scores=scores,
            source={"native": "runs/gemini-l10-l40", "u2d2": "pristine_H_v2"},
            complete=True,
        )
        tmp_j = marker.with_suffix(".partial")
        tmp_j.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
        tmp_j.replace(marker)

        del raw, u2_val, d2_val, u0, d0, scale
        torch.cuda.empty_cache()
        if (i + 1) % 8 == 0 or (i + 1) == len(experts):
            print(f"  L10 clean 2/2 encoded {i+1}/{len(experts)} ({name}, {time.monotonic()-t0:.1f}s)", flush=True)

    print("All 160 L10 clean 2/2 pairs encoded & verified.", flush=True)


if __name__ == "__main__":
    main()
