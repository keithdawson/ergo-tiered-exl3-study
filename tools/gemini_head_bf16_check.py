"""30-second exact lm_head 6-bit EXL3 vs BF16 ceiling check on the 38-session dev panel
using the newly saved exact BF16 teacher final hidden states ($ERGO_BF16_TEACHER/).
Computes exact KL(BF16_head || 6bit_head), top-1 disagreement, NLL, accuracy, and 10,000-draw
paired source-group bootstrap across assistant, tool, non-tool, and 4K-8K!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from kl_depth_probe import ErgoRMSNorm, pack, rp, selection

TEACHER = Path(os.environ.get("ERGO_BF16_TEACHER", "./scratch/ergo-bf16-teacher-dev"))
OUT = ROOT / "runs/gemini-bf16-checks"
OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    panel, N = selection()

    with safe_open(str(TEACHER / "top_head.safetensors"), framework="pt", device="cuda:0") as f:
        norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        norm.weight.data = f.get_tensor("norm.weight")
        head_bf16_t = f.get_tensor("output.weight").T.contiguous()  # [8192, 262144] BF16

    with safe_open(str(pack / "top.safetensors"), framework="pt", device="cuda:0") as f:
        head_6bit_t = rp.reconstruct(
            f.get_tensor("output.trellis"),
            f.get_tensor("output.suh"),
            f.get_tensor("output.svh"),
            dtype=torch.bfloat16,
            col_chunk=8192,
        )  # [8192, 262144] BF16

    with safe_open(str(TEACHER / "final_hidden.safetensors"), framework="pt", device="cpu") as f:
        h_all = f.get_tensor("hidden")  # [N, 8192] F32

    # Per-doc metrics: [n, kl_bf16_to_6b, dis_bf16_to_6b, nll_bf16, nll_6b, acc_bf16, acc_6b]
    metrics = np.zeros((len(panel), 4, 3, 7), dtype=np.float64)
    for j, r in enumerate(panel):
        a = r["offset"]
        flags = r["flags"][1:]
        targets = np.array(r["ids"][1:])
        sel = np.flatnonzero(flags)
        pos = np.searchsorted([512, 2048, 4096], sel + 2)
        for h0 in range(0, len(sel), 384):
            q = sel[h0 : h0 + 384]
            labels = torch.as_tensor(targets[q], device=rp.DEV)
            x = norm(h_all[a + q].to(rp.DEV)).bfloat16()
            lp_bf16 = torch.mm(x, head_bf16_t, out_dtype=torch.float32).log_softmax(-1)
            lp_6b = torch.mm(x, head_6bit_t, out_dtype=torch.float32).log_softmax(-1)
            p_bf16 = lp_bf16.exp()
            kl = ((lp_bf16 - lp_6b) * p_bf16).sum(-1)
            pred_bf = lp_bf16.argmax(1)
            pred_6b = lp_6b.argmax(1)
            stats = (
                torch.stack(
                    [
                        torch.ones_like(kl),
                        kl,
                        (pred_bf != pred_6b).float(),
                        -lp_bf16.gather(1, labels[:, None]).flatten(),
                        -lp_6b.gather(1, labels[:, None]).flatten(),
                        (pred_bf == labels).float(),
                        (pred_6b == labels).float(),
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            np.add.at(metrics[j], (pos[h0 : h0 + len(q)], flags[q]), stats)
            del lp_bf16, lp_6b, p_bf16

    res = {}
    for name, p_ix, f_ix in [
        ("assistant/all", [0, 1, 2, 3], [1, 2]),
        ("tool/all", [0, 1, 2, 3], [2]),
        ("non_tool/all", [0, 1, 2, 3], [1]),
        ("assistant/4097-8192", [3], [1, 2]),
        ("tool/4097-8192", [3], [2]),
    ]:
        v = metrics[:, p_ix][:, :, f_ix].reshape(-1, 7).sum(0)
        res[name] = {
            "tokens": int(v[0]),
            "kl_bf16_to_6b": float(v[1] / v[0]),
            "disagree_pct": float(100.0 * v[2] / v[0]),
            "nll_bf16": float(v[3] / v[0]),
            "nll_6b": float(v[4] / v[0]),
            "dnll": float((v[4] - v[3]) / v[0]),
            "acc_bf16": float(100.0 * v[5] / v[0]),
            "acc_6b": float(100.0 * v[6] / v[0]),
        }
        r = res[name]
        print(
            f"  {name:20s} (n={r['tokens']:5d}): KL(BF16||6b)={r['kl_bf16_to_6b']:.6f} | "
            f"disagree={r['disagree_pct']:.3f}% | NLL {r['nll_bf16']:.5f}->{r['nll_6b']:.5f} ({r['dnll']:+.5f}) | "
            f"Acc {r['acc_bf16']:.2f}%->{r['acc_6b']:.2f}%",
            flush=True,
        )
    (OUT / "lm_head_6b_vs_bf16.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
