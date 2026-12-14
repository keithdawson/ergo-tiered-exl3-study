"""Overnight Job 2 Stage A: Freeze the 5-layer early cascade plan (L1, L3, L4, L5, L7)
and fetch missing BF16 down_proj matrices for the 640 union experts (128/layer).

All 5 layers have native up_bits == 2 (L1/3/4/5 are 2/3, L7 is 2/4), so demoting to 2/2
only modifies down_proj (64 MiB BF16 per expert).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors
import pilot_placement as p

OUT = ROOT / "runs/gemini-early5-cascade"
PILOT = Path(os.environ.get("ERGO_BF16_PILOT", "./scratch/Ergo-pilot-192"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-early5-temp"))
LAYERS = [1, 3, 4, 5, 7]
NATIVE_DOWN = {1: 3, 3: 3, 4: 3, 5: 3, 7: 4}


def key(l: int, e: int) -> str:
    return f"l{l:02d}e{e:03d}"


def bf16_file(l: int, e: int) -> Path:
    old = PILOT / f"layer-{l:02d}/expert-{e:03d}.safetensors"
    return old if old.exists() else TMP / f"{key(l, e)}-down.safetensors"


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    tmp.replace(path)


def build_plan() -> dict:
    with np.load(ROOT / "ergo-calibration/results/v2/routes.npz", allow_pickle=False) as z:
        keep_m = z["mass"][:, z["keep"], 0]
        keep_share = (keep_m / keep_m.sum(-1, keepdims=True)).mean(1)
        tool_m = z["tool_mass"][:, 0]
        tool_share = tool_m / tool_m.sum(-1, keepdims=True)

    arms = {"early_64": 64, "early_96": 96, "early_128": 128}
    plan = {"layers": {}, "union": {}, "native_down": {str(l): NATIVE_DOWN[l] for l in LAYERS}, "fit_exposure": {}, "saved_mib": {}}

    for l in LAYERS:
        lo = np.argsort(p.score[l - 1] + p.guard[l - 1] * 2.0, kind="stable")
        assert not p.guard[l - 1, lo[:128]].any(), f"Guard expert hit in L{l}!"
        plan["layers"][str(l)] = {arm: sorted(lo[:cnt].tolist()) for arm, cnt in arms.items()}
        plan["union"][str(l)] = sorted(lo[:128].tolist())
        plan["fit_exposure"][str(l)] = {
            arm: {
                "n": cnt,
                "fit_score_pct": round(100.0 * float(p.score[l - 1, lo[:cnt]].sum()), 2),
                "keep_pct": round(100.0 * float(keep_share[l - 1, lo[:cnt]].sum()), 2),
                "tool_pct": round(100.0 * float(tool_share[l - 1, lo[:cnt]].sum()), 2),
            }
            for arm, cnt in arms.items()
        }

    for arm, cnt in arms.items():
        saved = sum(cnt * (NATIVE_DOWN[l] - 2) * 4 for l in LAYERS)
        plan["saved_mib"][arm] = saved
    assert plan["saved_mib"] == {"early_64": 1536, "early_96": 2304, "early_128": 3072}
    return plan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    fp = OUT / "plan.json"
    if fp.exists():
        assert json.loads(fp.read_text(encoding="utf-8")) == plan, "Existing plan.json mismatch!"
    else:
        save_json(fp, plan)

    print("=== Overnight Job 2: 5-Layer Early Cascade Plan (L1, L3, L4, L5, L7) ===", flush=True)
    print(f"  Saved MiB by arm: {plan['saved_mib']}", flush=True)
    for l in LAYERS:
        print(f"  L{l:02d} (2/{NATIVE_DOWN[l]}->2/2): {plan['fit_exposure'][str(l)]}", flush=True)

    targets = [(l, e) for l in LAYERS for e in plan["union"][str(l)]]
    todo = [(l, e) for l, e in targets if not bf16_file(l, e).exists()]
    print(f"Union total: {len(targets)} experts | Missing down_proj BF16: {len(todo)} (~{len(todo) * 2**26 / 1e9:.2f} GB)", flush=True)
    if "--fetch" not in sys.argv:
        return

    TMP.mkdir(parents=True, exist_ok=True)
    ck_dir = OUT / "bf16-sha"
    ck_dir.mkdir(exist_ok=True)
    src = Bf16Source(TMP / "cache", chunk_mib=16, workers=4)
    old_shas = {}
    if (PILOT / "manifest.jsonl").exists():
        old_shas = {
            PILOT / m["file"]: m["sha256"]
            for m in map(json.loads, (PILOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
        }

    with ThreadPoolExecutor(4) as pool:
        for idx, (l, e) in enumerate(targets, 1):
            dest = bf16_file(l, e)
            ck = ck_dir / f"{key(l, e)}.sha256"
            if dest in old_shas:
                sha = old_shas[dest]
            elif dest.exists() and ck.exists():
                sha = ck.read_text(encoding="utf-8").strip()
            else:
                tensors = []
                for name, dt, a, b, shape in src.expert_spans(l, e):
                    if name != "down_proj":
                        continue
                    assert dt == "BF16" and b - a == 2**26
                    shard = src.shard_of(f"layers.{l}.feed_forward.down_proj")
                    tensors.append((name, dt, shape, bytes(src.read_span(shard, a, b, pool))))
                assert len(tensors) == 1
                sha = write_safetensors(dest, tensors, dict(layer=l, expert=e, revision=REV))
            with dest.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha
            ck.write_text(sha, encoding="utf-8")
            if idx % 64 == 0 or idx == len(targets):
                print(f"  fetched/verified early5 BF16 {idx}/{len(targets)} ({key(l, e)})", flush=True)


if __name__ == "__main__":
    main()
