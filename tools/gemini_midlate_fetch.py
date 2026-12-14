"""Overnight Job 3 Stage B: Freeze 16 stratified experts/layer across L24, L28, L32, L48, L52, L56
(96 experts total, zero-leak fit ranking verified for nonzero fit & dev counts) and fetch BF16 tensors.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors
import pilot_placement as p

OUT = ROOT / "runs/gemini-bf16-midlate"
CAP_ROOT = Path(os.environ.get("ERGO_MIDLATE_CAP", "./scratch/ergo-midlate-cap"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-midlate-temp"))
LAYERS = [24, 28, 32, 48, 52, 56]
RECIPE = ROOT / "ergo-tiered-exl3-study/data/hbp-reference/recipe-3.25bpw.json"


def key(l: int, e: int) -> str:
    return f"l{l:02d}e{e:03d}"


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    tmp.replace(path)


def counts_from_capture(folder: Path, l: int) -> np.ndarray:
    files = sorted(folder.glob(f"input-{l:02d}-*.safetensors"))
    assert files, f"Missing captures in {folder} for L{l}"
    cnt = np.zeros(256, dtype=np.int64)
    for f in files:
        idx = load_file(str(f))["idx"].reshape(-1).long()
        cnt += torch.bincount(idx, minlength=256).numpy()
    return cnt


def build_plan(check_captures: bool = True) -> dict:
    rec = json.loads(RECIPE.read_text(encoding="utf-8"))
    plan = {"layers": {}}
    # Stratified positions inside each 64-expert quartile of fit-only rank (cold -> hot):
    # picks 4 experts per quartile = 16/layer spanning cold, mid-cold, mid-hot, and hot/tool.
    quartile_offsets = [
        ("q0_cold", [8, 24, 40, 56]),
        ("q1_midcold", [72, 88, 104, 120]),
        ("q2_midhot", [136, 152, 168, 184]),
        ("q3_hot", [200, 216, 232, 248]),
    ]
    for l in LAYERS:
        lo = np.argsort(p.score[l - 1] + p.guard[l - 1] * 2.0, kind="stable")
        fit_cnt = counts_from_capture(CAP_ROOT / "fit", l) if check_captures else np.ones(256, dtype=np.int64)
        dev_cnt = counts_from_capture(CAP_ROOT / "dev", l) if check_captures else np.ones(256, dtype=np.int64)

        chosen = []
        used = set()
        meta = {}
        for qtag, positions in quartile_offsets:
            for pos in positions:
                picked = None
                for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4):
                    idx_pos = min(max(pos + delta, 0), 255)
                    cand = int(lo[idx_pos])
                    if cand not in used and fit_cnt[cand] > 0 and dev_cnt[cand] > 0:
                        picked = (cand, idx_pos)
                        break
                assert picked is not None, f"Could not pick valid expert at L{l} pos {pos}"
                cand, idx_pos = picked
                used.add(cand)
                chosen.append(cand)
                meta[str(cand)] = {
                    "quartile": qtag,
                    "rank_cold_to_hot": idx_pos,
                    "fit_score": float(p.score[l - 1, cand]),
                    "guard": bool(p.guard[l - 1, cand]),
                    "fit_cap_count": int(fit_cnt[cand]),
                    "dev_cap_count": int(dev_cnt[cand]),
                }
        assert len(chosen) == 16
        plan["layers"][str(l)] = {
            "native": [int(rec["up_bits"][l]), int(rec["down_bits"][l])],
            "layer_weight": float(rec["layer_weights"][str(l)]),
            "experts": sorted(chosen),
            "meta": meta,
        }
    return plan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dry = "--dry" in sys.argv
    plan = build_plan(check_captures=not dry)
    fp = OUT / "plan.json"
    if not dry:
        save_json(fp, plan)

    print("=== Overnight Job 3: 6-Layer Mid/Late BF16 Depth Blind-Spot Plan ===", flush=True)
    for l in LAYERS:
        info = plan["layers"][str(l)]
        print(
            f"  L{l:02d} native={info['native']} lw={info['layer_weight']:.3f} experts={info['experts']}",
            flush=True,
        )
    if "--fetch" not in sys.argv:
        return

    TMP.mkdir(parents=True, exist_ok=True)
    ck_dir = OUT / "bf16-sha"
    ck_dir.mkdir(exist_ok=True)
    src = Bf16Source(TMP / "cache", chunk_mib=16, workers=4)
    targets = [(l, e) for l in LAYERS for e in plan["layers"][str(l)]["experts"]]

    with ThreadPoolExecutor(4) as pool:
        for idx, (l, e) in enumerate(targets, 1):
            dest = TMP / f"{key(l, e)}.safetensors"
            ck = ck_dir / f"{key(l, e)}.sha256"
            if dest.exists() and ck.exists():
                sha = ck.read_text(encoding="utf-8").strip()
            else:
                tensors = []
                for name, dt, a, b, shape in src.expert_spans(l, e):
                    if name not in ("up_proj", "down_proj"):
                        continue
                    assert dt == "BF16" and b - a == 2**26
                    shard = src.shard_of(f"layers.{l}.feed_forward.{name}")
                    tensors.append((name, dt, shape, bytes(src.read_span(shard, a, b, pool))))
                assert len(tensors) == 2
                sha = write_safetensors(dest, tensors, dict(layer=l, expert=e, revision=REV))
            with dest.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha
            ck.write_text(sha, encoding="utf-8")
            if idx % 16 == 0 or idx == len(targets):
                print(f"  fetched/verified mid/late BF16 {idx}/{len(targets)} ({key(l, e)})", flush=True)


if __name__ == "__main__":
    main()
