"""Overnight Job 3 Stage A: Capture fit (371,889 tok) and dev (136,574 tok) inputs for the
6 unmeasured mid/late blind-spot layers: L24, L28, L32, L48, L52, L56.

Saves captures under $ERGO_MIDLATE_CAP/{fit,dev}
and deletes temporary state files immediately upon completion.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kl_depth_probe as dp

CAP_ROOT = Path(os.environ.get("ERGO_MIDLATE_CAP", "./scratch/ergo-midlate-cap"))
LAYERS = {24, 28, 32, 48, 52, 56}
STOP_LAYER = max(LAYERS)


def capture_dev(cfg) -> None:
    cap_dir = CAP_ROOT / "dev"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("Mid/late dev capture already complete.", flush=True)
        return
    panel, n = dp.selection()
    selected = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    rows, total_n = dp.layout(panel, ["baseline"])
    assert total_n == n == selected["N"]
    dp.save(cap_dir / "design.json", {"N": n, "panel": selected["panel"], "layers": sorted(LAYERS)})

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/state")) / ("gemini-midlate-dev." + ext) for ext in ("a", "b")]
    dp.PILOT = set(LAYERS)
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, STOP_LAYER, 65536, True)
    for pf in paths:
        if pf.exists():
            pf.unlink()
    dp.save(cap_dir / "done.json", {"layers": sorted(LAYERS), "tokens": n})
    print(f"Mid/late dev capture complete ({n} tokens, layers {sorted(LAYERS)}).", flush=True)


def capture_fit(cfg) -> None:
    cap_dir = CAP_ROOT / "fit"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("Mid/late fit capture already complete.", flush=True)
        return
    ids = json.loads((ROOT / "runs/night-design/fit-360000.json").read_text(encoding="utf-8"))
    panel = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))["panel"]
    groups = {x["group"] for x in panel}
    token = Tokenizer.from_file(str(dp.pack / "tokenizer.json"))
    rr = []
    for p in sorted((dp.fit / "data").glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["id"] not in ids:
                continue
            assert r["split_group"] not in groups and not r["domain"].startswith("contrast_")
            ix = token.encode(r["text"], add_special_tokens=False).ids
            rr.append(dict(id=r["id"], ids=ix, length=len(ix)))
    rr.sort(key=lambda r: (-r["length"], r["id"]))
    assert sorted(r["id"] for r in rr) == sorted(ids)
    rows, n = dp.layout(rr, ["baseline"])
    expected = json.loads(Path(os.environ.get("ERGO_FIT_CAPTURE", "./scratch/ergo-pilot-capture")) / "design.json".read_text(encoding="utf-8"))
    design = dict(ids=[r["id"] for r in rows], tokens=n, chunk=65536)
    assert design == expected, "Fit design mismatch vs ergo-pilot-capture!"
    dp.save(cap_dir / "design.json", design)

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/state")) / ("gemini-midlate-fit." + ext) for ext in ("a", "b")]
    dp.PILOT = set(LAYERS)
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, STOP_LAYER, 65536, True)
    for pf in paths:
        if pf.exists():
            pf.unlink()
    dp.save(cap_dir / "done.json", {"layers": sorted(LAYERS), "tokens": n})
    print(f"Mid/late fit capture complete ({n} tokens, layers {sorted(LAYERS)}).", flush=True)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(str(dp.pack))
    cfg._attn_implementation = "sdpa"
    capture_dev(cfg)
    capture_fit(cfg)


if __name__ == "__main__":
    main()
