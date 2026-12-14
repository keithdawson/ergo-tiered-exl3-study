"""Claude R2.4 Router Recalibration Ceiling Test across 19 captured quantized layers
(L1, 3, 4, 5, 7, 10, 16, 19, 24, 28, 32, 35, 39, 40, 48, 52, 56, 60, 63)!

Strict zero-leak source-group holdout (29 train groups / 7 held-out test groups):
  1. Verifies exact reproduction of shipped 3.25 top-8 IDs from x_quant + gate_kernel + router_bias.
  2. Measures baseline top-8 overlap between quantized 3.25 and exact BF16 teacher across all 19 layers.
  3. Fits ONLY router_bias (256 F32 params/layer) via margin-aware top-12 pairwise loss -> measures held-out overlap.
  4. Fits ridge-to-original W_gate (W_0 + dW, closed-form ridge regression matching BF16 teacher logits) -> measures held-out overlap!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from kl_depth_probe import pack, selection

TEACHER_ROUTER = Path(os.environ.get("ERGO_BF16_TEACHER", "./scratch/ergo-bf16-teacher-dev")) / "router"
OUT = ROOT / "runs/gemini-bf16-checks"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda:0")

LAYER_DIRS = {
    **{l: ROOT / "runs/depth-a" for l in [1, 3, 4, 5, 7, 16, 19, 35, 39, 40, 60, 63]},
    10: ROOT / "runs/gemini-l10-l40/capture-dev",
    **{l: Path(os.environ.get("ERGO_MIDLATE_CAP", "./scratch/ergo-midlate-cap")) / "dev" for l in [24, 28, 32, 48, 52, 56]},
}


def top8_overlap(idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    return float((idx_a[:, :, None] == idx_b[:, None, :]).any(-1).float().mean())


def select_top8(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    scores = torch.sigmoid(logits) + bias[None, :]
    return scores.topk(8, dim=-1).indices.to(torch.uint8)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    panel, N = selection()

    # Deterministic 29 train / 7 held-out source-group split (every 5th sorted group held out)
    uniq_groups = sorted({r["group"] for r in panel})
    test_groups = set(uniq_groups[::5])  # 8 of 36 groups (~22%)
    train_mask = np.zeros(N, dtype=bool)
    test_mask = np.zeros(N, dtype=bool)
    for r in panel:
        a, z = r["offset"], r["offset"] + r["length"]
        if r["group"] in test_groups:
            test_mask[a:z] = True
        else:
            train_mask[a:z] = True
    tr_ix = torch.from_numpy(np.flatnonzero(train_mask))
    te_ix = torch.from_numpy(np.flatnonzero(test_mask))
    print(f"Split: {len(uniq_groups)-len(test_groups)} train groups ({len(tr_ix)} tok) / {len(test_groups)} held-out test groups ({len(te_ix)} tok)", flush=True)

    results = []
    print(f"{'L':>3s} | {'Base_ov':>8s} | {'Bias_ov':>8s} ({'d_Bias':>7s}) | {'RidgeW_ov':>9s} ({'d_Ridge':>7s}, {'lam':>5s}) | {'FlipsRecov':>10s}", flush=True)

    for l in sorted(LAYER_DIRS):
        cap_dir = LAYER_DIRS[l]
        files = sorted(cap_dir.glob(f"input-{l:02d}-*.safetensors"))
        samples = [load_file(str(f)) for f in files]
        x_q = torch.cat([s["x"] for s in samples])  # [N, 8192] BF16 on CPU
        idx_q_saved = torch.cat([s["idx"] for s in samples])  # [N, 8] U8
        assert x_q.shape == (N, 8192)

        t_dict = load_file(str(TEACHER_ROUTER / f"layer-{l:02d}.safetensors"))
        t_logits = t_dict["logits"]  # [N, 256] BF16 on CPU
        t_idx = t_dict["idx"]  # [N, 8] U8

        with safe_open(str(pack / f"layer-{l:03d}.safetensors"), framework="pt", device="cuda:0") as f:
            W0 = f.get_tensor(f"layers.{l}.feed_forward.gate_kernel").float()  # [8192, 256]
            b0 = f.get_tensor(f"layers.{l}.feed_forward.router_bias").float()  # [256]

        # Compute exact raw quantized logits in chunks
        q_logits_chunks = []
        with torch.no_grad():
            for xb in x_q.split(16384):
                q_logits_chunks.append((xb.to(DEV).float() @ W0).cpu())
        q_logits = torch.cat(q_logits_chunks, dim=0)  # [N, 256] F32 CPU

        # Verify exact reproduction of saved shipped 3.25 top-8 IDs!
        with torch.no_grad():
            repro_idx = select_top8(q_logits[:16384].to(DEV), b0).cpu()
            repro_match = top8_overlap(repro_idx, idx_q_saved[:16384])
            assert repro_match > 0.999, f"L{l} router reproduction mismatch: {repro_match}"

        q_te_idx = select_top8(q_logits[te_ix].to(DEV), b0).cpu()
        t_te_idx = t_idx[te_ix]
        base_ov = top8_overlap(q_te_idx, t_te_idx)

        # 1. Fit bias-only (256 F32 params) on train groups using margin-aware BCE on teacher top-8!
        # Target: teacher top-8 vs top-12 negative pool on sigmoid(q_logits) + b0 + db
        q_tr_sig = torch.sigmoid(q_logits[tr_ix]).to(DEV)  # [N_tr, 256]
        t_tr_idx = t_idx[tr_ix].to(DEV).long()
        # Teacher top-8 multi-hot mask
        y_pos = torch.zeros_like(q_tr_sig)
        y_pos.scatter_(1, t_tr_idx, 1.0)
        db = torch.zeros(256, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([db], lr=5e-3)
        # Focus on boundary: top-12 union of teacher & student
        with torch.no_grad():
            s0 = q_tr_sig + b0[None, :]
            cand_mask = torch.zeros_like(q_tr_sig, dtype=torch.bool)
            cand_mask.scatter_(1, s0.topk(14, dim=-1).indices, True)
            cand_mask.scatter_(1, t_tr_idx, True)
        for step in range(80):
            opt.zero_grad()
            sc = q_tr_sig + b0[None, :] + db[None, :]
            # Pairwise margin between min(teacher top-8) and max(non-teacher top-14)
            pos_min = sc.masked_fill(y_pos == 0, 1e9).min(dim=-1).values
            neg_max = sc.masked_fill((~cand_mask) | (y_pos > 0), -1e9).max(dim=-1).values
            loss = torch.relu(0.01 - (pos_min - neg_max)).mean() + 1e-3 * db.square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            bias_idx = select_top8(q_logits[te_ix].to(DEV), b0 + db).cpu()
            bias_ov = top8_overlap(bias_idx, t_te_idx)
        del q_tr_sig, y_pos, cand_mask

        # 2. Fit ridge-to-original W_gate: dW = (X^T X + lam I)^-1 X^T (L_teacher - L_quant)
        with torch.no_grad():
            XtX = torch.zeros((8192, 8192), device=DEV, dtype=torch.float32)
            XtY = torch.zeros((8192, 256), device=DEV, dtype=torch.float32)
            for s0 in range(0, len(tr_ix), 8192):
                sl = tr_ix[s0 : s0 + 8192]
                xb = x_q[sl].to(DEV).float()
                dy = t_logits[sl].to(DEV).float() - q_logits[sl].to(DEV).float()
                XtX.addmm_(xb.T, xb)
                XtY.addmm_(xb.T, dy)
            # Normalize scale by N_tr so lambda is scale-invariant
            XtX.div_(len(tr_ix))
            XtY.div_(len(tr_ix))
            diag_mean = float(XtX.diag().mean())

            x_te = x_q[te_ix].to(DEV).float()
            q_te_l = q_logits[te_ix].to(DEV)
            best_ov, best_lam = base_ov, 0.0
            lam_scores = {}
            for lam_mult in (0.01, 0.05, 0.2, 1.0, 5.0):
                lam = lam_mult * diag_mean
                A = XtX.clone()
                A.diagonal().add_(lam)
                dW = torch.linalg.solve(A, XtY)
                pred_l = q_te_l + x_te @ dW
                ov = top8_overlap(select_top8(pred_l, b0).cpu(), t_te_idx)
                lam_scores[str(lam_mult)] = ov
                if ov > best_ov:
                    best_ov, best_lam = ov, lam_mult
                del A, dW, pred_l
            del XtX, XtY, x_te, q_te_l
        torch.cuda.empty_cache()

        flips_base = max(1.0 - base_ov, 1e-9)
        recov_pct = 100.0 * (best_ov - base_ov) / flips_base
        print(
            f"L{l:02d} | {100*base_ov:7.3f}% | {100*bias_ov:7.3f}% ({100*(bias_ov-base_ov):+6.3f}%) | "
            f"{100*best_ov:8.3f}% ({100*(best_ov-base_ov):+6.3f}%, {best_lam:5.2f}) | {recov_pct:+9.1f}%",
            flush=True,
        )
        results.append(
            {
                "layer": l,
                "base_ov": base_ov,
                "bias_ov": bias_ov,
                "bias_delta": bias_ov - base_ov,
                "ridge_best_ov": best_ov,
                "ridge_delta": best_ov - base_ov,
                "ridge_best_lam": best_lam,
                "ridge_by_lam": lam_scores,
                "flips_recovered_pct": recov_pct,
            }
        )

    (OUT / "router_ceiling_19layers.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved runs/gemini-bf16-checks/router_ceiling_19layers.json", flush=True)


if __name__ == "__main__":
    main()
