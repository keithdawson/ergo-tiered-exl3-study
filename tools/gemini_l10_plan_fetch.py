"""Experiment 3 Stage A: Freeze the 224-expert L10/L40 union plan from fit-only ranking and fetch missing BF16 tensors.

Reuses $ERGO_PILOT_STORE where present; stages missing BF16 tensors into
$ERGO_L10_TMP (temporary scratch, safe to delete after encoding).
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

OUT = ROOT / "runs/gemini-l10-l40"
PILOT = Path(os.environ.get("ERGO_PILOT_STORE", "./scratch/ergo-pilot-192"))
TMP = Path(os.environ.get("ERGO_L10_TMP", "./scratch/ergo-l10-l40-temp"))


def key(l: int, e: int) -> str:
    return f"l{l:02d}e{e:03d}"


def bf16_file(l: int, e: int) -> Path:
    old = PILOT / f"layer-{l:02d}/expert-{e:03d}.safetensors"
    return old if old.exists() else TMP / f"{key(l, e)}.safetensors"


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    tmp.replace(path)


def build_plan() -> dict:
    # Exact fit-only ranking used by Codex in NOTE_FOR_GEMINI.md: ascending by p.score + 2*p.guard
    # Also compute exact fit-side equal-domain keep mean and tool gate mass for verification.
    with np.load(ROOT / "ergo-calibration/results/v2/routes.npz", allow_pickle=False) as z:
        keep_m = z["mass"][:, z["keep"], 0]  # (63, 38, 256)
        keep_share = (keep_m / keep_m.sum(-1, keepdims=True)).mean(1)  # (63, 256)
        tool_m = z["tool_mass"][:, 0]
        tool_share = tool_m / tool_m.sum(-1, keepdims=True)

    arms = {
        "balanced": {10: 64, 40: 64},
        "fixed_128": {10: 128, 40: 32},
        "aggressive": {10: 160, 40: 16},
    }
    plan = {"layers": {}, "union": {}, "fit_exposure": {}}
    for l in (10, 40):
        lo = np.argsort(p.score[l - 1] + p.guard[l - 1] * 2.0, kind="stable")
        max_n = max(arms[a][l] for a in arms)
        assert not p.guard[l - 1, lo[:max_n]].any(), f"Guard expert hit in L{l}!"
        plan["layers"][str(l)] = {
            arm: sorted(lo[: arms[arm][l]].tolist()) for arm in arms
        }
        plan["union"][str(l)] = sorted(lo[:max_n].tolist())
        plan["fit_exposure"][str(l)] = {
            arm: {
                "n": arms[arm][l],
                "keep_mean_pct": round(100.0 * float(keep_share[l - 1, lo[: arms[arm][l]]].sum()), 2),
                "tool_pct": round(100.0 * float(tool_share[l - 1, lo[: arms[arm][l]]].sum()), 2),
            }
            for arm in arms
        }
    # Verify exact equal-byte savings: 8 MiB/expert at L10 (3/3->2/2), 16 MiB/expert at L40 (4/4->2/2)
    for arm in arms:
        mib = 8 * len(plan["layers"]["10"][arm]) + 16 * len(plan["layers"]["40"][arm])
        assert mib == 1536, (arm, mib)
    return plan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    fp = OUT / "plan.json"
    if fp.exists():
        assert json.loads(fp.read_text(encoding="utf-8")) == plan, "Existing plan.json mismatch!"
    else:
        save_json(fp, plan)

    print("=== Frozen L10 (3/3->2/2, 8 MiB) & L40 (4/4->2/2, 16 MiB) Union Plan ===", flush=True)
    for l_str in ("10", "40"):
        print(f"  L{l_str} union={len(plan['union'][l_str])}: {plan['fit_exposure'][l_str]}", flush=True)

    targets = [(int(l_str), e) for l_str in ("10", "40") for e in plan["union"][l_str]]
    todo = [(l, e) for l, e in targets if not bf16_file(l, e).exists()]
    print(
        f"Union total: {len(targets)} experts | Missing BF16 files: {len(todo)} "
        f"(~{len(todo) * 2 * 2**26 / 1e9:.2f} GB)",
        flush=True,
    )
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
                print(f"  fetched/verified {idx}/{len(targets)} ({key(l, e)})", flush=True)


if __name__ == "__main__":
    main()
