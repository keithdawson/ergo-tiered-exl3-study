"""Overnight Job 1 Stage A: Freeze the L40 whole-layer equal-byte bit-swap plan (all 256 experts)
and fetch missing BF16 up/down matrices into temporary scratch (auto-deleted after encoding).

Arms (all five tiered/uniform arms consume exact 6,144 MiB = 3.0000 bpw, saving 2,048 MiB vs 4/4):
  - uniform_33:      256 x 3/3
  - three_bucket_64:  64 x 2/2 + 128 x 3/3 +  64 x 4/4
  - three_bucket_96:  96 x 2/2 +  64 x 3/3 +  96 x 4/4
  - two_bucket_128:  128 x 2/2 +   0 x 3/3 + 128 x 4/4
  - asym_43:          96 x 2/2 + 128 x 4/3 +  32 x 4/4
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

OUT = ROOT / "runs/gemini-l40-bitswap"
PILOT = Path(os.environ.get("ERGO_BF16_PILOT", "./scratch/Ergo-pilot-192"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-l40-bitswap-temp"))
LAYER = 40


def key(e: int) -> str:
    return f"l{LAYER:02d}e{e:03d}"


def bf16_file(e: int) -> Path:
    old = PILOT / f"layer-{LAYER:02d}/expert-{e:03d}.safetensors"
    return old if old.exists() else TMP / f"{key(e)}.safetensors"


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    tmp.replace(path)


def build_plan() -> dict:
    with np.load(ROOT / "ergo-calibration/results/v2/routes.npz", allow_pickle=False) as z:
        keep_m = z["mass"][:, z["keep"], 0]  # (63, 38, 256)
        keep_share = (keep_m / keep_m.sum(-1, keepdims=True)).mean(1)
        tool_m = z["tool_mass"][:, 0]
        tool_share = tool_m / tool_m.sum(-1, keepdims=True)

    # Zero-leak fit-only ranking identical to Exp 3 & Codex's pilot_placement:
    # ascending by score + 2*guard (coldest first, guarded experts forced to hottest end).
    lo = np.argsort(p.score[LAYER - 1] + p.guard[LAYER - 1] * 2.0, kind="stable")
    assert not p.guard[LAYER - 1, lo[:128]].any(), "Guard expert entered cold-128!"

    # Define exact per-expert (u, d) maps for every equal-byte 3.00 bpw arm
    arm_specs = {
        "uniform_33": [(256, "u3d3")],
        "three_bucket_64": [(64, "u2d2"), (128, "u3d3"), (64, "u4d4")],
        "three_bucket_96": [(96, "u2d2"), (64, "u3d3"), (96, "u4d4")],
        "two_bucket_128": [(128, "u2d2"), (128, "u4d4")],
        "asym_43": [(96, "u2d2"), (128, "u4d3"), (32, "u4d4")],
    }
    bits_map = {"u2d2": 4, "u3d3": 6, "u4d3": 7, "u4d4": 8}

    arms = {}
    exposure = {}
    for arm_name, segs in arm_specs.items():
        pos = 0
        assign = {}
        buckets = {"u2d2": [], "u3d3": [], "u4d3": [], "u4d4": []}
        for count, tag in segs:
            exps = lo[pos : pos + count].tolist()
            pos += count
            for e in exps:
                assign[str(e)] = tag
                buckets[tag].append(e)
        assert pos == 256
        total_bits = sum(bits_map[t] for t in assign.values())
        assert total_bits == 256 * 6 == 1536, (arm_name, total_bits)
        # Verify guarded experts never drop below 4/4 in any tiered arm (and only 3/3 in uniform_33)
        if arm_name != "uniform_33":
            for e in np.flatnonzero(p.guard[LAYER - 1]):
                assert assign[str(int(e))] == "u4d4", (arm_name, int(e), assign[str(int(e))])

        arms[arm_name] = {k: sorted(v) for k, v in buckets.items() if v}
        low_idx = np.array(buckets["u2d2"], dtype=int)
        hi_idx = np.array(buckets["u4d4"], dtype=int)
        exposure[arm_name] = {
            "counts": {k: len(v) for k, v in buckets.items() if v},
            "mib": total_bits * 4,
            "bpw": round(total_bits / 512.0, 4),
            "u2d2_fit_score_pct": round(100.0 * float(p.score[LAYER - 1, low_idx].sum()), 2) if len(low_idx) else 0.0,
            "u2d2_keep_pct": round(100.0 * float(keep_share[LAYER - 1, low_idx].sum()), 2) if len(low_idx) else 0.0,
            "u2d2_tool_pct": round(100.0 * float(tool_share[LAYER - 1, low_idx].sum()), 2) if len(low_idx) else 0.0,
            "u4d4_fit_score_pct": round(100.0 * float(p.score[LAYER - 1, hi_idx].sum()), 2) if len(hi_idx) else 0.0,
            "u4d4_tool_pct": round(100.0 * float(tool_share[LAYER - 1, hi_idx].sum()), 2) if len(hi_idx) else 0.0,
        }

    return {
        "layer": LAYER,
        "native": [4, 4],
        "ranked_cold_to_hot": lo.tolist(),
        "need_u2d2": sorted(lo[:128].tolist()),
        "need_u4d3": sorted(lo[96:224].tolist()),
        "need_u3d3": list(range(256)),
        "need_u4d4": list(range(256)),
        "arms": arms,
        "exposure": exposure,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    fp = OUT / "plan.json"
    if fp.exists():
        assert json.loads(fp.read_text(encoding="utf-8")) == plan, "Existing plan.json mismatch!"
    else:
        save_json(fp, plan)

    print("=== Overnight Job 1: L40 Equal-Byte (3.00 bpw / 6,144 MiB) Bit-Swap Plan ===", flush=True)
    for arm, exp in plan["exposure"].items():
        print(f"  {arm:16s}: {exp}", flush=True)

    todo = [e for e in range(256) if not bf16_file(e).exists()]
    print(f"All 256 L40 experts | Missing BF16: {len(todo)} (~{len(todo) * 2 * 2**26 / 1e9:.2f} GB)", flush=True)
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
        for idx, e in enumerate(range(256), 1):
            dest = bf16_file(e)
            ck = ck_dir / f"{key(e)}.sha256"
            if dest in old_shas:
                sha = old_shas[dest]
            elif dest.exists() and ck.exists():
                sha = ck.read_text(encoding="utf-8").strip()
            else:
                tensors = []
                for name, dt, a, b, shape in src.expert_spans(LAYER, e):
                    if name not in ("up_proj", "down_proj"):
                        continue
                    assert dt == "BF16" and b - a == 2**26
                    shard = src.shard_of(f"layers.{LAYER}.feed_forward.{name}")
                    tensors.append((name, dt, shape, bytes(src.read_span(shard, a, b, pool))))
                assert len(tensors) == 2
                sha = write_safetensors(dest, tensors, dict(layer=LAYER, expert=e, revision=REV))
            with dest.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == sha
            ck.write_text(sha, encoding="utf-8")
            if idx % 32 == 0 or idx == 256:
                print(f"  fetched/verified L40 BF16 {idx}/256 ({key(e)})", flush=True)


if __name__ == "__main__":
    main()
