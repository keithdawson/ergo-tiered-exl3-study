"""Stage 2A: Capture fit (371,889 tok) and dev (136,446 tok) inputs for the 10 unmeasured
GPU-margin & Hawk-depth-peak layers from Claude's margin_spotchecks.json:
  L2, L11, L21, L26, L27, L33, L41, L53, L58, L61.

Saves captures under cache/ergo-gemini-spotchecks-cap/{dev,fit} and deletes temporary
F:/ state files immediately upon completion.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kl_depth_probe as dp

CAP_ROOT = Path(os.environ.get("ERGO_SPOTCHECKS_CAP_DIR", "cache/ergo-spotchecks-cap"))
NEW_LAYERS = {2, 11, 21, 26, 27, 33, 41, 53, 58, 61}
STOP_LAYER = max(NEW_LAYERS)


def capture_dev(cfg) -> None:
    cap_dir = CAP_ROOT / "dev"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("Spotchecks dev capture already complete.", flush=True)
        return
    panel, n = dp.selection()
    selected = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]
    rows, total_n = dp.layout(panel, ["baseline"])
    assert total_n == n == selected["N"]
    dp.save(cap_dir / "design.json", {"N": n, "panel": selected["panel"], "layers": sorted(NEW_LAYERS)})

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / ("gemini-spotchecks-dev." + ext) for ext in ("a", "b")]
    dp.PILOT = set(NEW_LAYERS)
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, STOP_LAYER, 65536, True)
    for pf in paths:
        pf.unlink(missing_ok=True)
    dp.save(cap_dir / "done.json", {"layers": sorted(NEW_LAYERS), "tokens": n})
    print(f"Spotchecks dev capture complete ({n} tokens, layers {sorted(NEW_LAYERS)}).", flush=True)


def capture_fit(cfg) -> None:
    cap_dir = CAP_ROOT / "fit"
    cap_dir.mkdir(parents=True, exist_ok=True)
    if (cap_dir / "done.json").exists():
        print("Spotchecks fit capture already complete.", flush=True)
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
    expected = json.loads(Path("cache/ergo-pilot-capture/design.json").read_text(encoding="utf-8"))
    design = dict(ids=[r["id"] for r in rows], tokens=n, chunk=65536)
    assert design == expected, "Fit design mismatch vs ergo-pilot-capture!"
    dp.save(cap_dir / "design.json", design)

    paths = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / ("gemini-spotchecks-fit." + ext) for ext in ("a", "b")]
    dp.PILOT = set(NEW_LAYERS)
    dp.forward(cap_dir, paths, rows, n, ["baseline"], cfg, 0.0, 0, STOP_LAYER, 65536, True)
    for pf in paths:
        pf.unlink(missing_ok=True)
    dp.save(cap_dir / "done.json", {"layers": sorted(NEW_LAYERS), "tokens": n})
    print(f"Spotchecks fit capture complete ({n} tokens, layers {sorted(NEW_LAYERS)}).", flush=True)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(str(dp.pack))
    cfg._attn_implementation = "sdpa"
    capture_dev(cfg)
    capture_fit(cfg)


if __name__ == "__main__":
    main()
