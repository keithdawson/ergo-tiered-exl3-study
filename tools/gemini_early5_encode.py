"""Overnight Job 2 Stage B: Encode down_proj (native dk + 2-bit) for all 640 union experts
across L1, L3, L4, L5, L7 conditioned on shipped up_proj (u0), with pristine Hd.clone()
and live invariance checks.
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

OUT = ROOT / "runs/gemini-early5-cascade"
MAT = OUT / "matrices"
PILOT = Path(os.environ.get("ERGO_BF16_PILOT", "./scratch/Ergo-pilot-192"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-early5-temp"))
FIT = Path(os.environ.get("ERGO_FIT_CAPTURE", "./scratch/ergo-pilot-capture"))
DEV_DIR = ROOT / "runs/depth-a"
LAYERS = [1, 3, 4, 5, 7]
NATIVE_DOWN = {1: 3, 3: 3, 4: 3, 5: 3, 7: 4}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bf16_file(l: int, e: int) -> Path:
    old = PILOT / f"layer-{l:02d}/expert-{e:03d}.safetensors"
    return old if old.exists() else TMP / f"l{l:02d}e{e:03d}-down.safetensors"


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    MAT.mkdir(parents=True, exist_ok=True)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    n_fit = json.loads((FIT / "design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((DEV_DIR / "design.json").read_text(encoding="utf-8"))["N"]
    tools = torch.from_numpy(np.load(DEV_DIR / "tool.npy"))
    ck_dir = OUT / "bf16-sha"

    def act(x, u):
        return relu(x @ u).square_()

    t_all = time.monotonic()
    for l in LAYERS:
        dk = NATIVE_DOWN[l]
        experts = plan["union"][str(l)]
        train = examples(FIT, l, n_fit)
        test = examples(DEV_DIR, l, n_dev)
        xp, _ = background(train[0])

        for i, e in enumerate(experts):
            name = f"l{l:02d}e{e:03d}"
            marker = MAT / f"{name}.json"
            if marker.exists():
                rec = json.loads(marker.read_text(encoding="utf-8"))
                if rec.get("complete") and all(sha256(MAT / fn) == sh for fn, sh in rec["sha"].items()):
                    continue

            t0 = time.monotonic()
            src = bf16_file(l, e)
            assert sha256(src) == (ck_dir / f"{name}.sha256").read_text(encoding="utf-8").strip()

            raw = load_file(str(src), device="cuda:0")
            u0, d0, scale = base_expert(l, e)
            xc, wc, _ = gather(train, e)
            x, w, ix = gather(test, e)
            s = float(wc.sum())
            assert s > 0

            # Build pristine down Hessian conditioned on shipped up_proj u0
            Hd = torch.zeros((4096, 4096), device=DEV)
            for xx, ww in zip(xc.split(4096), wc.split(4096)):
                a = act(xx, u0).float()
                Hd.addmm_((a * ww[:, None]).T, a)
            for part in xp.split(4096):
                a = act(part, u0).float()
                Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))
            Hd_snap = Hd.clone() if i < 2 else None

            verify = (i % 32 == 0)
            p_nat = MAT / f"{name}-d{dk}.safetensors"
            d_nat, det_nat = encode(raw["down_proj"], Hd.clone(), 1.01 * s, dk, "down", l, verify=verify, export=p_nat)
            if Hd_snap is not None:
                assert torch.equal(Hd, Hd_snap), f"Hd mutated on d{dk}!"

            p_low = MAT / f"{name}-d2.safetensors"
            d_low, det_low = encode(raw["down_proj"], Hd.clone(), 1.01 * s, 2, "down", l, verify=verify, export=p_low)
            if Hd_snap is not None:
                assert torch.equal(Hd, Hd_snap), "Hd mutated on d2!"
            del Hd, Hd_snap

            out_sha = {p_nat.name: sha256(p_nat), p_low.name: sha256(p_low)}
            scores = {}
            if len(x):
                strict = tools[ix].to(DEV)

                def pred(d):
                    return (rms_norm((act(x, u0) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

                ref = pred(raw["down_proj"])
                scores["shipped"] = metrics(pred(d0), ref, w, strict)
                scores[f"ship_up_d{dk}"] = metrics(pred(d_nat), ref, w, strict)
                scores["ship_up_d2"] = metrics(pred(d_low), ref, w, strict)

            rec = dict(
                layer=l,
                expert=e,
                native=[2, dk],
                fit=len(xc),
                dev=len(x),
                tool=int(tools[ix].sum()) if len(x) else 0,
                sha=out_sha,
                codec={f"d{dk}": det_nat, "d2": det_low},
                scores=scores,
                complete=True,
            )
            tmp_j = marker.with_suffix(".partial")
            tmp_j.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
            tmp_j.replace(marker)

            del raw, d_nat, d_low, u0, d0, scale
            torch.cuda.empty_cache()
            if (i + 1) % 32 == 0 or (i + 1) == len(experts):
                print(
                    f"  L{l:02d} encoded {i+1}/{len(experts)} ({name}, {time.monotonic()-t0:.1f}s, total {(time.monotonic()-t_all)/60:.1f}m)",
                    flush=True,
                )
        del train, test, xp
        torch.cuda.empty_cache()

    print(f"All 640 early-5 experts cleanly encoded in {(time.monotonic()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
