"""Experiment 3 Stage B: Capture Layer 10 fit (371,889 tok) and dev (136,574 tok) inputs using frozen lists.

Runs layers 0..10 ONLY (baseline HBP 3.25) and saves input-10-*.safetensors under
runs/gemini-l10-l40/capture-fit/ and runs/gemini-l10-l40/capture-dev/.
Deletes its temporary $ERGO_STATE_DIR/gemini-l10-cap* state files on completion.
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

OUT = ROOT / "runs/gemini-l10-l40"


def capture_fit_l10(cfg) -> None:
    cap_dir = OUT / "capture-fit"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("L10 fit capture already complete.", flush=True)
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
    expected = json.loads(Path(os.environ.get("ERGO_PILOT_CAPTURE", "./scratch/ergo-pilot-capture")) / "design.json".read_text(encoding="utf-8"))
    design = dict(ids=[r["id"] for r in rows], tokens=n, chunk=65536)
    assert design == expected, "Fit design mismatch vs ergo-pilot-capture!"
    dp.save(cap_dir / "design.json", design)

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/route-state")) / ("gemini-l10-fit." + ext) for ext in ("a", "b")]
    dp.PILOT = {10}
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, 10, 65536, True)
    for pf in paths:
        if pf.exists():
            pf.unlink()
    dp.save(cap_dir / "done.json", {"layer": 10, "tokens": n})
    print(f"L10 fit capture complete ({n} tokens).", flush=True)


def capture_dev_l10(cfg) -> None:
    cap_dir = OUT / "capture-dev"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("L10 dev capture already complete.", flush=True)
        return
    panel, n = dp.selection()
    selected = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    rows, total_n = dp.layout(panel, ["baseline"])
    assert total_n == n == selected["N"]
    dp.save(cap_dir / "design.json", {"N": n, "panel": selected["panel"]})

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/route-state")) / ("gemini-l10-dev." + ext) for ext in ("a", "b")]
    dp.PILOT = {10}
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, 10, 65536, True)
    for pf in paths:
        if pf.exists():
            pf.unlink()
    dp.save(cap_dir / "done.json", {"layer": 10, "tokens": n})
    print(f"L10 dev capture complete ({n} tokens).", flush=True)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(str(dp.pack))
    cfg._attn_implementation = "sdpa"
    capture_dev_l10(cfg)
    capture_fit_l10(cfg)


if __name__ == "__main__":
    main()
