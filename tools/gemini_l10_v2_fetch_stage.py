"""Experiment 3 v2 Stage A: Stage verified clean native pairs (v1) + clean L40 2/2 pairs (cross-290)
and fetch ONLY the 160 L10 BF16 experts for clean pristine-Hessian 2/2 re-encoding.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors
import pilot_placement as p

V1 = ROOT / "runs/gemini-l10-l40"
CROSS = ROOT / "runs/cross-290"
OUT = ROOT / "runs/gemini-l10-l40-v2"
MAT = OUT / "matrices"
TMP = Path(os.environ.get("ERGO_L10_TMP", "./scratch/ergo-l10-v2-temp"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MAT.mkdir(parents=True, exist_ok=True)

    # 1. Copy frozen plan and enrich with dev-excluded fit exposures alongside v2 retrospective exposures
    plan = json.loads((V1 / "plan.json").read_text(encoding="utf-8"))
    # Compute exact dev-excluded fit exposures from pilot_placement (same ranking set!)
    dev_excl_exp = {}
    for l_str in ("10", "40"):
        l = int(l_str)
        dev_excl_exp[l_str] = {}
        for arm, exps in plan["layers"][l_str].items():
            idx = np.array(exps, dtype=int)
            dev_excl_exp[l_str][arm] = {
                "n": len(exps),
                "keep_mean_pct": round(100.0 * float(p.keep_share[l - 1, idx].sum()), 2) if hasattr(p, "keep_share") else None,
                "score_mass_pct": round(100.0 * float(p.score[l - 1, idx].sum()), 2),
            }
    plan["dev_excluded_ranking_mass"] = dev_excl_exp
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    # 2. Stage & verify all 64 clean L40 experts (native from V1 + 2/2 from CROSS)
    l40_union = plan["union"]["40"]
    for e in l40_union:
        name = f"l40e{e:03d}"
        v1_rec = json.loads((V1 / "matrices" / f"{name}.json").read_text(encoding="utf-8"))
        cr_rec = json.loads((CROSS / f"{name}.json").read_text(encoding="utf-8"))
        out_sha = {}
        # Native u4/d4 from V1 (verified clean by Codex)
        for tag in ("u4", "d4"):
            fn = f"{name}-{tag}.safetensors"
            src = V1 / "matrices" / fn
            assert sha256(src) == v1_rec["sha"][fn], f"V1 native sha mismatch {fn}"
            dst = MAT / fn
            if not dst.exists() or sha256(dst) != v1_rec["sha"][fn]:
                shutil.copy2(src, dst)
            out_sha[fn] = v1_rec["sha"][fn]
        # Clean u2/d2 from CROSS (verified clean pristine-H by Codex)
        for tag, cr_proj in (("u2", "up_proj"), ("d2", "down_proj")):
            cr_fn = f"{name}-{cr_proj}.safetensors"
            dst_fn = f"{name}-{tag}.safetensors"
            src = CROSS / cr_fn
            assert sha256(src) == cr_rec["sha"][cr_fn], f"CROSS 2/2 sha mismatch {cr_fn}"
            dst = MAT / dst_fn
            if not dst.exists() or sha256(dst) != cr_rec["sha"][cr_fn]:
                shutil.copy2(src, dst)
            out_sha[dst_fn] = cr_rec["sha"][cr_fn]

        rec = dict(
            layer=40,
            expert=e,
            native=[4, 4],
            fit=v1_rec["fit"],
            dev=v1_rec["dev"],
            tool=v1_rec["tool"],
            sha=out_sha,
            codec={
                "u4": v1_rec["codec"]["u4"],
                "d4": v1_rec["codec"]["d4"],
                "u2": cr_rec["up_proj"],
                "d2": cr_rec["down_proj"],
            },
            scores={
                "shipped": v1_rec["scores"]["shipped"],
                "fresh_native": v1_rec["scores"]["fresh_native"],
                "u2d2": cr_rec["converted"],
            },
            source={"native": "runs/gemini-l10-l40", "u2d2": "runs/cross-290"},
            complete=True,
        )
        (MAT / f"{name}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"Staged & SHA256-verified all {len(l40_union)} clean L40 experts (native + cross-290 2/2).", flush=True)

    # 3. Stage & verify all 160 clean L10 native u3/d3 pairs from V1
    l10_union = plan["union"]["10"]
    for e in l10_union:
        name = f"l10e{e:03d}"
        v1_rec = json.loads((V1 / "matrices" / f"{name}.json").read_text(encoding="utf-8"))
        for tag in ("u3", "d3"):
            fn = f"{name}-{tag}.safetensors"
            src = V1 / "matrices" / fn
            assert sha256(src) == v1_rec["sha"][fn], f"V1 L10 native sha mismatch {fn}"
            dst = MAT / fn
            if not dst.exists() or sha256(dst) != v1_rec["sha"][fn]:
                shutil.copy2(src, dst)
    print(f"Staged & SHA256-verified all {len(l10_union)} clean L10 native (3/3) pairs.", flush=True)

    # 4. Fetch ONLY the 160 L10 BF16 experts into temporary scratch
    TMP.mkdir(parents=True, exist_ok=True)
    ck_dir = OUT / "bf16-sha"
    ck_dir.mkdir(exist_ok=True)
    src_hf = Bf16Source(TMP / "cache", chunk_mib=16, workers=4)
    with ThreadPoolExecutor(4) as pool:
        for i, e in enumerate(l10_union, 1):
            name = f"l10e{e:03d}"
            dest = TMP / f"{name}.safetensors"
            ck = ck_dir / f"{name}.sha256"
            if dest.exists() and ck.exists() and sha256(dest) == ck.read_text(encoding="utf-8").strip():
                pass
            else:
                tensors = []
                for tname, dt, a, b, shape in src_hf.expert_spans(10, e):
                    if tname not in ("up_proj", "down_proj"):
                        continue
                    assert dt == "BF16" and b - a == 2**26
                    shard = src_hf.shard_of(f"layers.10.feed_forward.{tname}")
                    tensors.append((tname, dt, shape, bytes(src_hf.read_span(shard, a, b, pool))))
                assert len(tensors) == 2
                sh = write_safetensors(dest, tensors, dict(layer=10, expert=e, revision=REV))
                assert sha256(dest) == sh
                ck.write_text(sh, encoding="utf-8")
            if i % 16 == 0 or i == len(l10_union):
                print(f"  fetched/verified L10 BF16 {i}/{len(l10_union)} ({name})", flush=True)


if __name__ == "__main__":
    main()
