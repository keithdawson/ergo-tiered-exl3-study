"""Stage 2B: Freeze target GPU-margin spot-check experts from runs/claude-residence-dp/margin_spotchecks.json
across 10 newly captured layers (L2, L11, L21, L26, L27, L33, L41, L53, L58, L61) plus 5 already-captured
layers (L24, L28, L35, L39, L60), verify nonzero fit & dev routing counts, and fetch BF16 tensors.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors

OUT = ROOT / "runs/gemini-spotchecks"
TMP = Path(os.environ.get("ERGO_SPOTCHECKS_TEMP_DIR", "cache/ergo-spotchecks-temp"))
RECIPE = ROOT / "ergo-tiered-exl3-study/data/hbp-reference/recipe-3.25bpw.json"
SPOTCHECKS = ROOT / "runs/claude-residence-dp/margin_spotchecks.json"

CAP_SOURCES = {
    **{l: (os.environ.get("ERGO_SPOTCHECKS_FIT_DIR", "cache/ergo-spotchecks-cap/fit"), os.environ.get("ERGO_SPOTCHECKS_DEV_DIR", "cache/ergo-spotchecks-cap/dev")) for l in (2, 11, 21, 26, 27, 33, 41, 53, 58, 61)},
    **{l: (os.environ.get("ERGO_MIDLATE_FIT_DIR", "cache/ergo-midlate-cap/fit"), os.environ.get("ERGO_MIDLATE_DEV_DIR", "cache/ergo-midlate-cap/dev")) for l in (24, 28)},
    **{l: (os.environ.get("ERGO_PILOT_CAP_DIR", "cache/ergo-pilot-capture"), str(ROOT / "runs/depth-a")) for l in (35, 39, 60)},
}

# Quota per layer (total ~78 high-priority unmeasured GPU-margin experts)
LAYER_QUOTA = {
    2: 8,   # Includes all 6 recurring L2 candidates + top 2 by priority
    11: 6,
    21: 6,
    24: 4,
    26: 6,
    27: 6,
    28: 4,
    33: 6,
    35: 4,
    39: 4,
    41: 6,
    53: 4,
    58: 6,
    60: 4,
    61: 6,
}

# Explicit high-priority experts named in Claude's SUMMARY.md (always included first if valid)
MUST_INCLUDE = {
    2: [25, 61, 104, 160, 169, 226, 192, 56],
    21: [129],
    26: [250],
    28: [252],
    33: [83],
    35: [40],
    39: [183],
    53: [100],
}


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
    sc = json.loads(SPOTCHECKS.read_text(encoding="utf-8"))

    # Merge highest-priority record per (layer, expert) across all caps (67, 68, 72, 76)
    by_l: dict[int, dict[int, dict]] = defaultdict(dict)
    for cap, payload in sc["caps"].items():
        for row in payload["experts"]:
            l, e = int(row["layer"]), int(row["expert"])
            prev = by_l[l].get(e)
            if prev is None or row["priority"] > prev["priority"]:
                rec_e = dict(row)
                rec_e["top_cap"] = cap
                rec_e["caps"] = sorted(set((prev["caps"] if prev else []) + [cap]))
                by_l[l][e] = rec_e
            else:
                prev["caps"] = sorted(set(prev["caps"] + [cap]))

    plan = {"layers": {}}
    total = 0
    for l in sorted(LAYER_QUOTA):
        fit_dir, dev_dir = Path(CAP_SOURCES[l][0]), Path(CAP_SOURCES[l][1])
        fit_cnt = counts_from_capture(fit_dir, l) if check_captures else np.ones(256, dtype=np.int64)
        dev_cnt = counts_from_capture(dev_dir, l) if check_captures else np.ones(256, dtype=np.int64)

        ranked = sorted(by_l[l].values(), key=lambda x: -x["priority"])
        ordered_ids = []
        for e in MUST_INCLUDE.get(l, []):
            if e in by_l[l] and e not in ordered_ids:
                ordered_ids.append(e)
        for row in ranked:
            e = int(row["expert"])
            if e not in ordered_ids:
                ordered_ids.append(e)

        chosen = []
        meta = {}
        quota = LAYER_QUOTA[l]
        for e in ordered_ids:
            if len(chosen) >= quota:
                break
            if fit_cnt[e] > 0 and dev_cnt[e] > 0:
                chosen.append(e)
                info = by_l[l][e]
                meta[str(e)] = {
                    "priority": float(info["priority"]),
                    "margin": float(info["margin"]),
                    "top_cap": info["top_cap"],
                    "caps": info["caps"],
                    "chosen_dp": info["chosen"],
                    "native_dp": info["native"],
                    "demoted_dp": bool(info["demoted"]),
                    "fit_cap_count": int(fit_cnt[e]),
                    "dev_cap_count": int(dev_cnt[e]),
                }
        assert len(chosen) > 0, f"No valid spotcheck experts found for L{l}"
        total += len(chosen)
        plan["layers"][str(l)] = {
            "native": [int(rec["up_bits"][l]), int(rec["down_bits"][l])],
            "layer_weight": float(rec["layer_weights"][str(l)]),
            "fit_dir": str(fit_dir),
            "dev_dir": str(dev_dir),
            "experts": sorted(chosen),
            "meta": meta,
        }
    plan["total_experts"] = total
    return plan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dry = "--dry" in sys.argv
    plan = build_plan(check_captures=not dry)
    if not dry:
        save_json(OUT / "plan.json", plan)

    print(f"=== Stage 2B: Claude GPU-Margin Spot-Check Plan ({plan['total_experts']} experts / {len(plan['layers'])} layers) ===", flush=True)
    for ls, info in plan["layers"].items():
        print(f"  L{int(ls):02d} native={info['native']} lw={info['layer_weight']:.3f} n={len(info['experts'])} experts={info['experts']}", flush=True)

    if "--fetch" not in sys.argv:
        return

    TMP.mkdir(parents=True, exist_ok=True)
    ck_dir = OUT / "bf16-sha"
    ck_dir.mkdir(exist_ok=True)
    src = Bf16Source(TMP / "cache", chunk_mib=16, workers=4)
    targets = [(int(ls), e) for ls, info in plan["layers"].items() for e in info["experts"]]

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
            if idx % 10 == 0 or idx == len(targets):
                print(f"  fetched/verified spotcheck BF16 {idx}/{len(targets)} ({key(l, e)})", flush=True)


if __name__ == "__main__":
    main()
