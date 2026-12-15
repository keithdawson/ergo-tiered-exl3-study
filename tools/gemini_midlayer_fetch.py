"""Stage 3A: Freeze L24 + L28 Mid-Layer Cascade & 3/4 -> 4/3 Flip Verification Plan (fit-only ranking)
and fetch required BF16 experts (144 in L24 + 256 in L28 = 400 experts, ~50 GB temp).
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import Bf16Source, REV, write_safetensors
import pilot_placement as p

OUT = ROOT / "runs/gemini-midlayer-l24-l28"
TMP = Path(os.environ.get("ERGO_MIDLAYER_TEMP_DIR", "cache/ergo-midlayer-temp"))


def key(l: int, e: int) -> str:
    return f"l{l:02d}e{e:03d}"


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    tmp.replace(path)


def build_plan() -> dict:
    plan = {"layers": {}}
    for l in (24, 28):
        lo = np.argsort(p.score[l - 1] + p.guard[l - 1] * 2.0, kind="stable").tolist()
        plan["layers"][str(l)] = {
            "native": [3, 3] if l == 24 else [3, 4],
            "cold64": sorted(lo[:64]),
            "cold96": sorted(lo[:96]),
            "cold144": sorted(lo[:144]),
            "union": sorted(lo[:144]) if l == 24 else list(range(256)),
            "shares": {
                "cold64": float(p.score[l - 1, lo[:64]].sum()),
                "cold96": float(p.score[l - 1, lo[:96]].sum()),
                "cold144": float(p.score[l - 1, lo[:144]].sum()),
            },
        }
    return plan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    save_json(OUT / "plan.json", plan)
    for ls, info in plan["layers"].items():
        print(f"L{ls} native={info['native']} union={len(info['union'])} shares={info['shares']}", flush=True)

    if "--fetch" not in sys.argv:
        return

    TMP.mkdir(parents=True, exist_ok=True)
    ck_dir = OUT / "bf16-sha"
    ck_dir.mkdir(exist_ok=True)
    src = Bf16Source(TMP / "cache", chunk_mib=16, workers=4)
    targets = [(int(ls), e) for ls in ("24", "28") for e in plan["layers"][ls]["union"]]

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
            if idx % 32 == 0 or idx == len(targets):
                print(f"  fetched/verified midlayer BF16 {idx}/{len(targets)} ({key(l, e)})", flush=True)


if __name__ == "__main__":
    main()
