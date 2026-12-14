"""Experiment 3 Stage C: Encode BOTH fresh native-width (L10 3/3, L40 4/4) AND 2/2 for the 224-expert union.

Uses exllamav3 (run under venvs/ergo-quant). Verifies BF16 SHA256, writes verified trellises and
local BF16 dev metrics into runs/gemini-l10-l40/matrices/.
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

from gemini_l10_plan_fetch import OUT, bf16_file, key, save_json
from pilot_codec import DEV, encode
from pilot_measure import background, base_expert, examples, gather, metrics

MAT = OUT / "matrices"
FIT_40 = Path(os.environ.get("ERGO_PILOT_CAPTURE", "./scratch/ergo-pilot-capture"))
DEV_40 = ROOT / "runs/depth-a"
FIT_10 = OUT / "capture-fit"
DEV_10 = OUT / "capture-dev"


@torch.inference_mode()
def encode_layer(l: int, experts: list[int], native_k: int) -> None:
    fit_dir = FIT_10 if l == 10 else FIT_40
    dev_dir = DEV_10 if l == 10 else DEV_40
    n_fit = json.loads((fit_dir / "design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((dev_dir / "design.json").read_text(encoding="utf-8"))["N"]
    train = examples(fit_dir, l, n_fit)
    test = examples(dev_dir, l, n_dev)
    tools = torch.from_numpy(np.load(DEV_40 / "tool.npy"))
    xp, hs = background(train[0])

    def act(x, u):
        return relu(x @ u).square_()

    ck_dir = OUT / "bf16-sha"
    for i, e in enumerate(experts):
        name = key(l, e)
        marker = MAT / f"{name}.json"
        if marker.exists():
            rec = json.loads(marker.read_text(encoding="utf-8"))
            if rec.get("complete") and all(
                hashlib.sha256((MAT / fn).read_bytes()).hexdigest() == sh
                for fn, sh in rec["sha"].items()
            ):
                continue
        t0 = time.monotonic()
        ck = ck_dir / f"{name}.sha256"
        assert ck.exists(), f"Missing fetched BF16 checksum for {name}"
        src = bf16_file(l, e)
        with src.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == ck.read_text(encoding="utf-8").strip()

        raw = load_file(str(src), device="cuda:0")
        u0, d0, scale = base_expert(l, e)
        xc, wc, _ = gather(train, e)
        x, w, ix = gather(test, e)
        s = float(wc.sum())
        assert s > 0, (l, e)

        info = dict(
            layer=l,
            expert=e,
            native=[native_k, native_k],
            fit=len(xc),
            dev=len(x),
            tool=int(tools[ix].sum()) if len(x) else 0,
            sha={},
            codec={},
            scores={},
        )

        # Up Hessian depends only on fit input x (shared across native_k and 2-bit!)
        Hu = hs.mul(0.01 * s / len(train[0]))
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = xx.float()
            Hu.addmm_((a * ww[:, None]).T, a, alpha=1.0 / len(train[0]))

        encoded_pairs = {}
        for k in (native_k, 2):
            up_path = MAT / f"{name}-u{k}.safetensors"
            u_val, u_det = encode(raw["up_proj"], Hu.clone(), 1, k, "up", l, verify=(i % 32 == 0), export=up_path)
            info["codec"][f"u{k}"] = u_det
            info["sha"][up_path.name] = hashlib.sha256(up_path.read_bytes()).hexdigest()

            Hd = torch.zeros((4096, 4096), device=DEV)
            for xx, ww in zip(xc.split(4096), wc.split(4096)):
                a = act(xx, u_val).float()
                Hd.addmm_((a * ww[:, None]).T, a)
            for part in xp.split(4096):
                a = act(part, u_val).float()
                Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))

            dn_path = MAT / f"{name}-d{k}.safetensors"
            d_val, d_det = encode(raw["down_proj"], Hd, 1.01 * s, k, "down", l, verify=(i % 32 == 0), export=dn_path)
            info["codec"][f"d{k}"] = d_det
            info["sha"][dn_path.name] = hashlib.sha256(dn_path.read_bytes()).hexdigest()
            del Hd
            encoded_pairs[k] = (u_val, d_val)

        del Hu
        if len(x):
            strict = tools[ix].to(DEV)

            def pred(u, d):
                return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

            ref = pred(raw["up_proj"], raw["down_proj"])
            info["scores"]["shipped"] = metrics(pred(u0, d0), ref, w, strict)
            info["scores"]["fresh_native"] = metrics(pred(*encoded_pairs[native_k]), ref, w, strict)
            info["scores"]["u2d2"] = metrics(pred(*encoded_pairs[2]), ref, w, strict)

        info["complete"] = True
        save_json(marker, info)
        del raw, encoded_pairs, u0, d0, scale
        torch.cuda.empty_cache()
        if (i + 1) % 8 == 0 or (i + 1) == len(experts):
            print(f"  L{l:02d} encoded {i+1}/{len(experts)} ({name}, {time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    MAT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    encode_layer(10, plan["union"]["10"], native_k=3)
    encode_layer(40, plan["union"]["40"], native_k=4)
    print("All 224 union experts encoded & verified.", flush=True)


if __name__ == "__main__":
    main()
