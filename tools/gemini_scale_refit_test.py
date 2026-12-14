"""Quick zero-leak test of Idea #2: closed-form expert_output_norm.scale shrinkage refit
on the 16 L40 BF16 experts cached in $ERGO_BF16_PILOT using clean encoded matrices
in runs/gemini-l40-bitswap/matrices/. Fits alpha strictly on fit tokens, scores on held-out dev!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pilot_codec import DEV, reconstruct
from pilot_measure import base_expert, examples, gather, metrics

FIT = Path(os.environ.get("ERGO_FIT_CAPTURE", "./scratch/ergo-pilot-capture"))
DEV_DIR = ROOT / "runs/depth-a"
PILOT = Path(os.environ.get("ERGO_BF16_PILOT", "./scratch/Ergo-pilot-192")) / "layer-40"
MAT = ROOT / "runs/gemini-l40-bitswap/matrices"
LAYER = 40


def load_recon(e: int, tag: str):
    t = load_file(str(MAT / f"l{LAYER:02d}e{e:03d}-{tag}.safetensors"), device="cuda:0")
    return reconstruct(t["trellis"], t["suh"], t["svh"], dtype=torch.bfloat16)


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    n_fit = json.loads((FIT / "design.json").read_text())["tokens"]
    n_dev = json.loads((DEV_DIR / "design.json").read_text())["N"]
    train = examples(FIT, LAYER, n_fit)
    test = examples(DEV_DIR, LAYER, n_dev)
    tools = torch.from_numpy(np.load(DEV_DIR / "tool.npy"))

    exps = sorted(int(p.stem.split("-")[1]) for p in PILOT.glob("expert-*.safetensors"))
    print(f"Testing {len(exps)} L40 BF16 experts: {exps}", flush=True)

    def act(x, u):
        return relu(x @ u).square_()

    def run_out(x, u, d, sc):
        return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * sc).bfloat16()

    for width_name, utag, dtag in [("u2d2", "u2", "d2"), ("u3d3", "u3", "d3"), ("u4d4", "u4", "d4")]:
        tot_base = tot_scalar = tot_chan10 = tot_chan100 = 0.0
        tool_base = tool_scalar = tool_chan10 = tool_chan100 = 0.0
        n_ok = 0
        for e in exps:
            if not (MAT / f"l40e{e:03d}-{utag}.safetensors").exists():
                continue
            n_ok += 1
            raw = load_file(str(PILOT / f"expert-{e:03d}.safetensors"), device="cuda:0")
            _, _, scale = base_expert(LAYER, e)
            uq, dq = load_recon(e, utag), load_recon(e, dtag)
            xc, wc, _ = gather(train, e)
            x, w, ix = gather(test, e)
            strict = tools[ix].to(DEV)

            # Compute fit-side weighted channel moments in chunks
            num = torch.zeros(8192, device=DEV, dtype=torch.float64)
            den = torch.zeros(8192, device=DEV, dtype=torch.float64)
            for xx, ww in zip(xc.split(2048), wc.split(2048)):
                yb = run_out(xx, raw["up_proj"], raw["down_proj"], scale).double()
                yq = run_out(xx, uq, dq, scale).double()
                w2 = (ww.double() ** 2)[:, None]
                num += (w2 * yb * yq).sum(0)
                den += (w2 * yq * yq).sum(0)

            # 1. Single scalar shrinkage alpha
            alpha_s = float(num.sum() / den.sum().clamp_min(1e-12))
            # 2. Per-channel ridge toward 1.0: (num + lam * mean_den) / (den + lam * mean_den)
            md = den.mean()
            a_c10 = ((num + 0.1 * md) / (den + 0.1 * md)).clamp(0.85, 1.15).float()
            a_c100 = ((num + 1.0 * md) / (den + 1.0 * md)).clamp(0.85, 1.15).float()

            ref = run_out(x, raw["up_proj"], raw["down_proj"], scale)
            m0 = metrics(run_out(x, uq, dq, scale), ref, w, strict)
            ms = metrics(run_out(x, uq, dq, scale * alpha_s), ref, w, strict)
            mc1 = metrics(run_out(x, uq, dq, scale * a_c10), ref, w, strict)
            mc2 = metrics(run_out(x, uq, dq, scale * a_c100), ref, w, strict)

            tot_base += m0["gated_sse"]; tool_base += m0["tool_sse"]
            tot_scalar += ms["gated_sse"]; tool_scalar += ms["tool_sse"]
            tot_chan10 += mc1["gated_sse"]; tool_chan10 += mc1["tool_sse"]
            tot_chan100 += mc2["gated_sse"]; tool_chan100 += mc2["tool_sse"]
            del raw, uq, dq
        print(
            f"  {width_name} (n={n_ok:2d}): "
            f"base={tot_base:.2f}/{tool_base:.2f} | "
            f"scalar={tot_scalar:.2f} ({100*(tot_scalar/tot_base-1):+.2f}%) / tool {100*(tool_scalar/tool_base-1):+.2f}% | "
            f"chan_r0.1={tot_chan10:.2f} ({100*(tot_chan10/tot_base-1):+.2f}%) / tool {100*(tool_chan10/tool_base-1):+.2f}% | "
            f"chan_r1.0={tot_chan100:.2f} ({100*(tot_chan100/tot_base-1):+.2f}%) / tool {100*(tool_chan100/tool_base-1):+.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
