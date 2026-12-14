"""Overnight Job 1 Stage B: Encode all 256 L40 experts cleanly with pristine H.clone()
and live invariance checks!

Matrices exported per expert e in 0..255:
  - u4, d4 (all 256)          -> fresh_44 & hot buckets
  - u3, d3 (all 256)          -> uniform_33 & middle buckets (d3 calibrated on u3!)
  - u2, d2 (cold 128)         -> cold buckets (d2 calibrated on u2!)
  - d3u4   (mid 128: 96..223) -> asym_43 middle bucket (d3 calibrated cleanly on u4!)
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

OUT = ROOT / "runs/gemini-l40-bitswap"
MAT = OUT / "matrices"
PILOT = Path(os.environ.get("ERGO_BF16_PILOT", "./scratch/Ergo-pilot-192"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-l40-bitswap-temp"))
FIT = Path(os.environ.get("ERGO_FIT_CAPTURE", "./scratch/ergo-pilot-capture"))
DEV_DIR = ROOT / "runs/depth-a"
LAYER = 40


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bf16_file(e: int) -> Path:
    old = PILOT / f"layer-{LAYER:02d}/expert-{e:03d}.safetensors"
    return old if old.exists() else TMP / f"l{LAYER:02d}e{e:03d}.safetensors"


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    MAT.mkdir(parents=True, exist_ok=True)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    need_u2d2 = set(plan["need_u2d2"])
    need_u4d3 = set(plan["need_u4d3"])

    n_fit = json.loads((FIT / "design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((DEV_DIR / "design.json").read_text(encoding="utf-8"))["N"]
    train = examples(FIT, LAYER, n_fit)
    test = examples(DEV_DIR, LAYER, n_dev)
    tools = torch.from_numpy(np.load(DEV_DIR / "tool.npy"))
    xp, hs = background(train[0])

    def act(x, u):
        return relu(x @ u).square_()

    def build_hd(u_val, xc, wc, s):
        Hd = torch.zeros((4096, 4096), device=DEV)
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = act(xx, u_val).float()
            Hd.addmm_((a * ww[:, None]).T, a)
        for part in xp.split(4096):
            a = act(part, u_val).float()
            Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))
        return Hd

    ck_dir = OUT / "bf16-sha"
    t_all = time.monotonic()

    for i, e in enumerate(range(256)):
        name = f"l{LAYER:02d}e{e:03d}"
        marker = MAT / f"{name}.json"
        if marker.exists():
            rec = json.loads(marker.read_text(encoding="utf-8"))
            if rec.get("complete") and all(sha256(MAT / fn) == sh for fn, sh in rec["sha"].items()):
                continue

        t0 = time.monotonic()
        src = bf16_file(e)
        assert sha256(src) == (ck_dir / f"{name}.sha256").read_text(encoding="utf-8").strip()

        raw = load_file(str(src), device="cuda:0")
        u0, d0, scale = base_expert(LAYER, e)
        xc, wc, _ = gather(train, e)
        x, w, ix = gather(test, e)
        s = float(wc.sum())
        assert s > 0

        # Build pristine up Hessian and verify zero mutation across all widths
        Hu = hs.mul(0.01 * s / len(train[0]))
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = xx.float()
            Hu.addmm_((a * ww[:, None]).T, a, alpha=1.0 / len(train[0]))
        Hu_snap = Hu.clone() if i < 3 else None

        verify = (i % 32 == 0)
        out_sha = {}
        codec = {}
        pairs = {}

        # 1. u4 + d4 (all 256) + optional d3u4 (mid 128, calibrated on u4!)
        p_u4 = MAT / f"{name}-u4.safetensors"
        u4_val, codec["u4"] = encode(raw["up_proj"], Hu.clone(), 1, 4, "up", LAYER, verify=verify, export=p_u4)
        out_sha[p_u4.name] = sha256(p_u4)
        if Hu_snap is not None:
            assert torch.equal(Hu, Hu_snap), "Hu mutated on u4!"

        Hd4 = build_hd(u4_val, xc, wc, s)
        Hd4_snap = Hd4.clone() if i < 3 else None
        p_d4 = MAT / f"{name}-d4.safetensors"
        d4_val, codec["d4"] = encode(raw["down_proj"], Hd4.clone(), 1.01 * s, 4, "down", LAYER, verify=verify, export=p_d4)
        out_sha[p_d4.name] = sha256(p_d4)
        if Hd4_snap is not None:
            assert torch.equal(Hd4, Hd4_snap), "Hd4 mutated on d4!"
        pairs["u4d4"] = (u4_val, d4_val)

        if e in need_u4d3:
            p_d3u4 = MAT / f"{name}-d3u4.safetensors"
            d3u4_val, codec["d3u4"] = encode(raw["down_proj"], Hd4.clone(), 1.01 * s, 3, "down", LAYER, verify=verify, export=p_d3u4)
            out_sha[p_d3u4.name] = sha256(p_d3u4)
            pairs["u4d3"] = (u4_val, d3u4_val)
        del Hd4, Hd4_snap

        # 2. u3 + d3 (all 256, d3 calibrated on u3!)
        p_u3 = MAT / f"{name}-u3.safetensors"
        u3_val, codec["u3"] = encode(raw["up_proj"], Hu.clone(), 1, 3, "up", LAYER, verify=verify, export=p_u3)
        out_sha[p_u3.name] = sha256(p_u3)
        if Hu_snap is not None:
            assert torch.equal(Hu, Hu_snap), "Hu mutated on u3!"

        Hd3 = build_hd(u3_val, xc, wc, s)
        p_d3 = MAT / f"{name}-d3.safetensors"
        d3_val, codec["d3"] = encode(raw["down_proj"], Hd3.clone(), 1.01 * s, 3, "down", LAYER, verify=verify, export=p_d3)
        out_sha[p_d3.name] = sha256(p_d3)
        pairs["u3d3"] = (u3_val, d3_val)
        del Hd3

        # 3. u2 + d2 (cold 128, d2 calibrated on u2!)
        if e in need_u2d2:
            p_u2 = MAT / f"{name}-u2.safetensors"
            u2_val, codec["u2"] = encode(raw["up_proj"], Hu.clone(), 1, 2, "up", LAYER, verify=verify, export=p_u2)
            out_sha[p_u2.name] = sha256(p_u2)
            if Hu_snap is not None:
                assert torch.equal(Hu, Hu_snap), "Hu mutated on u2!"
            Hd2 = build_hd(u2_val, xc, wc, s)
            p_d2 = MAT / f"{name}-d2.safetensors"
            d2_val, codec["d2"] = encode(raw["down_proj"], Hd2.clone(), 1.01 * s, 2, "down", LAYER, verify=verify, export=p_d2)
            out_sha[p_d2.name] = sha256(p_d2)
            pairs["u2d2"] = (u2_val, d2_val)
            del Hd2

        del Hu, Hu_snap

        # Local dev SSE scores against BF16 truth
        scores = {}
        if len(x):
            strict = tools[ix].to(DEV)

            def pred(u, d):
                return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

            ref = pred(raw["up_proj"], raw["down_proj"])
            scores["shipped"] = metrics(pred(u0, d0), ref, w, strict)
            for tag, (uv, dv) in pairs.items():
                scores[tag] = metrics(pred(uv, dv), ref, w, strict)

        rec = dict(
            layer=LAYER,
            expert=e,
            native=[4, 4],
            fit=len(xc),
            dev=len(x),
            tool=int(tools[ix].sum()) if len(x) else 0,
            sha=out_sha,
            codec=codec,
            scores=scores,
            complete=True,
        )
        tmp_j = marker.with_suffix(".partial")
        tmp_j.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
        tmp_j.replace(marker)

        del raw, pairs, u0, d0, scale
        torch.cuda.empty_cache()
        if (i + 1) % 16 == 0 or (i + 1) == 256:
            print(
                f"  L40 encoded {i+1}/256 ({name}, {time.monotonic()-t0:.1f}s, total {(time.monotonic()-t_all)/60:.1f}m)",
                flush=True,
            )

    print(f"All 256 L40 experts cleanly encoded in {(time.monotonic()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
