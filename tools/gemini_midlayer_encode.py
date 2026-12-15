"""Stage 3B: Encode L24 (144 cold: 3/3 + 2/2) and L28 (256: 3/4 + 4/3; 144 cold: + 2/2) cleanly
with pristine H.clone() & live torch.equal invariance checks, reusing already-captured
cache/ergo-gemini-midlate-cap/{fit,dev}. Auto-deletes temp BF16 upon completion.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import os
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pilot_codec import DEV, encode
from pilot_measure import background, base_expert, examples, gather, metrics

OUT = ROOT / "runs/gemini-midlayer-l24-l28"
MAT = OUT / "matrices"
TMP = Path(os.environ.get("ERGO_MIDLAYER_TEMP_DIR", "cache/ergo-midlayer-temp"))
CAP_ROOT = Path(os.environ.get("ERGO_MIDLATE_CAP_DIR", "cache/ergo-midlate-cap"))
DEV_TOOL = ROOT / "runs/depth-a/tool.npy"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    MAT.mkdir(parents=True, exist_ok=True)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    n_fit = json.loads((CAP_ROOT / "fit/design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((CAP_ROOT / "dev/design.json").read_text(encoding="utf-8"))["N"]
    tools = torch.from_numpy(np.load(DEV_TOOL))
    ck_dir = OUT / "bf16-sha"

    def act(x, u):
        return relu(x @ u).square_()

    def build_hd(u_val, xc, wc, s, xp):
        Hd = torch.zeros((4096, 4096), device=DEV)
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = act(xx, u_val).float()
            Hd.addmm_((a * ww[:, None]).T, a)
        for part in xp.split(4096):
            a = act(part, u_val).float()
            Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))
        return Hd

    t_all = time.monotonic()

    for l in (24, 28):
        info = plan["layers"][str(l)]
        union = info["union"]
        cold144 = set(info["cold144"])

        train = examples(CAP_ROOT / "fit", l, n_fit)
        test = examples(CAP_ROOT / "dev", l, n_dev)
        xp, hs = background(train[0])

        for i, e in enumerate(union):
            name = f"l{l:02d}e{e:03d}"
            marker = MAT / f"{name}.json"
            if marker.exists():
                rec = json.loads(marker.read_text(encoding="utf-8"))
                if rec.get("complete") and all(sha256(MAT / fn) == sh for fn, sh in rec["sha"].items()):
                    continue

            t0 = time.monotonic()
            src = TMP / f"{name}.safetensors"
            assert sha256(src) == (ck_dir / f"{name}.sha256").read_text(encoding="utf-8").strip()

            raw = load_file(str(src), device="cuda:0")
            u0, d0, scale = base_expert(l, e)
            xc, wc, _ = gather(train, e)
            x, w, ix = gather(test, e)
            s = float(wc.sum())
            assert s > 0

            Hu = hs.mul(0.01 * s / len(train[0]))
            for xx, ww in zip(xc.split(4096), wc.split(4096)):
                a = xx.float()
                Hu.addmm_((a * ww[:, None]).T, a, alpha=1.0 / len(train[0]))
            Hu_snap = Hu.clone() if i < 3 else None

            verify = (i % 32 == 0)
            out_sha = {}
            codec = {}
            pairs = {}

            # 1. Native pair: L24 -> u3+d3, L28 -> u3+d4 (calibrated on u3!)
            p_u3 = MAT / f"{name}-u3.safetensors"
            u3_val, codec["u3"] = encode(raw["up_proj"], Hu.clone(), 1, 3, "up", l, verify=verify, export=p_u3)
            out_sha[p_u3.name] = sha256(p_u3)
            if Hu_snap is not None:
                assert torch.equal(Hu, Hu_snap), f"Hu mutated on L{l} u3!"

            Hd3 = build_hd(u3_val, xc, wc, s, xp)
            dn_nat_k = 3 if l == 24 else 4
            p_dn = MAT / f"{name}-d{dn_nat_k}.safetensors"
            dn_val, codec[f"d{dn_nat_k}"] = encode(
                raw["down_proj"], Hd3.clone(), 1.01 * s, dn_nat_k, "down", l, verify=verify, export=p_dn
            )
            out_sha[p_dn.name] = sha256(p_dn)
            pairs[f"u3d{dn_nat_k}"] = (u3_val, dn_val)
            del Hd3

            # 2. L28 flipped 4/3 (all 256 experts, d3u4 calibrated cleanly on u4!)
            if l == 28:
                p_u4 = MAT / f"{name}-u4.safetensors"
                u4_val, codec["u4"] = encode(raw["up_proj"], Hu.clone(), 1, 4, "up", l, verify=verify, export=p_u4)
                out_sha[p_u4.name] = sha256(p_u4)
                if Hu_snap is not None:
                    assert torch.equal(Hu, Hu_snap), "Hu mutated on L28 u4!"
                Hd4 = build_hd(u4_val, xc, wc, s, xp)
                p_d3u4 = MAT / f"{name}-d3u4.safetensors"
                d3u4_val, codec["d3u4"] = encode(
                    raw["down_proj"], Hd4.clone(), 1.01 * s, 3, "down", l, verify=verify, export=p_d3u4
                )
                out_sha[p_d3u4.name] = sha256(p_d3u4)
                pairs["u4d3"] = (u4_val, d3u4_val)
                del Hd4

            # 3. Cold-144 -> 2/2 (d2 calibrated on u2!)
            if e in cold144:
                p_u2 = MAT / f"{name}-u2.safetensors"
                u2_val, codec["u2"] = encode(raw["up_proj"], Hu.clone(), 1, 2, "up", l, verify=verify, export=p_u2)
                out_sha[p_u2.name] = sha256(p_u2)
                if Hu_snap is not None:
                    assert torch.equal(Hu, Hu_snap), f"Hu mutated on L{l} u2!"
                Hd2 = build_hd(u2_val, xc, wc, s, xp)
                p_d2 = MAT / f"{name}-d2.safetensors"
                d2_val, codec["d2"] = encode(
                    raw["down_proj"], Hd2.clone(), 1.01 * s, 2, "down", l, verify=verify, export=p_d2
                )
                out_sha[p_d2.name] = sha256(p_d2)
                pairs["u2d2"] = (u2_val, d2_val)
                del Hd2

            # Local BF16 verification metrics on dev
            scores = {}
            if len(x) > 0:
                strict = tools[ix].to(DEV)
                def pred(u, d):
                    return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()
                ref = pred(raw["up_proj"], raw["down_proj"])
                scores["shipped"] = metrics(pred(u0, d0), ref, w, strict)
                for tag, (uv, dv) in pairs.items():
                    scores[tag] = metrics(pred(uv, dv), ref, w, strict)

            del Hu, Hu_snap, raw, u0, d0, scale, pairs
            rec = dict(
                layer=l,
                expert=e,
                fit=len(xc),
                dev=len(x),
                sha=out_sha,
                codec=codec,
                scores=scores,
                seconds=round(time.monotonic() - t0, 2),
                complete=True,
            )
            tmp_j = marker.with_suffix(".partial")
            tmp_j.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
            tmp_j.replace(marker)
            torch.cuda.empty_cache()

            if (i + 1) % 16 == 0 or (i + 1) == len(union):
                print(f"  L{l:02d} encoded {i+1}/{len(union)} ({name}, {rec['seconds']:.1f}s)", flush=True)

        del train, test, xp, hs
        torch.cuda.empty_cache()

    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
        print(f"Cleaned temporary BF16 folder: {TMP}", flush=True)
    print(f"Stage 3B midlayer encode finished in {(time.monotonic()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
