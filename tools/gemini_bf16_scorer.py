"""Shared True BF16-Teacher Scorer: scores ANY multi-profile forward state file directly against
cache/ergo-bf16-teacher-dev/{final_hidden,top_head}.safetensors!

Computes exact KL(BF16_teacher || arm) with ZERO shared-tensor bias, plus top-1 disagreement
vs BF16, reference NLL, top-1 accuracy, and 10,000-draw paired source-group bootstrap CIs
across all position bands (1-512, 513-2048, 2049-4096, 4097-8192) and slices!
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

from kl_depth_probe import ErgoRMSNorm, pack, rp, save

TEACHER = Path(os.environ.get("ERGO_BF16_TEACHER_DIR", "cache/ergo-bf16-teacher-dev"))


@torch.no_grad()
def score_against_bf16_teacher(
    state_path: Path,
    out: Path,
    panel: list[dict],
    N: int,
    profiles: list[str],
    contrasts: list[tuple[str, int, int]],
) -> None:
    # Exact BF16 teacher norm + head
    with safe_open(str(TEACHER / "top_head.safetensors"), framework="pt", device="cuda:0") as f:
        t_norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        t_norm.weight.data = f.get_tensor("norm.weight")
        t_head_t = f.get_tensor("output.weight").T.contiguous()  # [8192, 262144] BF16

    # Shipped 6-bit EXL3 head (used by all quantized candidate models!)
    with safe_open(str(pack / "top.safetensors"), framework="pt", device="cuda:0") as f:
        q_norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        q_norm.weight.data = f.get_tensor("norm.weight")
        q_head_t = rp.reconstruct(
            f.get_tensor("output.trellis"),
            f.get_tensor("output.suh"),
            f.get_tensor("output.svh"),
            dtype=torch.bfloat16,
            col_chunk=8192,
        )

    with safe_open(str(TEACHER / "final_hidden.safetensors"), framework="pt", device="cpu") as f:
        h_teacher = f.get_tensor("hidden")  # [N, 8192] F32

    state = np.memmap(state_path, dtype=np.float32, mode="c", shape=(len(profiles), N, 8192))
    # Metrics per (doc, profile, pos[4], flag[3], 7):
    # [count, kl_vs_bf16, dis_vs_bf16, kl_vs_ship, dis_vs_ship, nll, acc]
    metrics = np.zeros((len(panel), len(profiles), 4, 3, 7), dtype=np.float64)

    for j, r in enumerate(panel):
        a = r["offset"]
        flags = r["flags"][1:]
        targets = np.array(r["ids"][1:])
        sel = np.flatnonzero(flags)
        pos = np.searchsorted([512, 2048, 4096], sel + 2)
        for h0 in range(0, len(sel), 384):
            q = sel[h0 : h0 + 384]
            labels = torch.as_tensor(targets[q], device=rp.DEV)

            # 1. Exact BF16 teacher distribution
            xt = h_teacher[a + q].to(rp.DEV)
            t_lp = torch.mm(t_norm(xt).bfloat16(), t_head_t, out_dtype=torch.float32).log_softmax(-1)
            t_p = t_lp.exp()
            t_pred = t_lp.argmax(1)

            # 2. Shipped 3.25 reference (profile 0)
            xs = torch.from_numpy(state[0, a + q]).to(rp.DEV)
            s_lp = torch.mm(q_norm(xs).bfloat16(), q_head_t, out_dtype=torch.float32).log_softmax(-1)
            s_p = s_lp.exp()
            s_pred = s_lp.argmax(1)

            for b, name in enumerate(profiles):
                if b == 0:
                    logp, pred = s_lp, s_pred
                else:
                    x = torch.from_numpy(state[b, a + q]).to(rp.DEV)
                    logp = torch.mm(q_norm(x).bfloat16(), q_head_t, out_dtype=torch.float32).log_softmax(-1)
                    pred = logp.argmax(1)

                kl_bf16 = ((t_lp - logp) * t_p).sum(-1)
                kl_ship = ((s_lp - logp) * s_p).sum(-1)
                stats = (
                    torch.stack(
                        [
                            torch.ones_like(kl_bf16),
                            kl_bf16,
                            (t_pred != pred).float(),
                            kl_ship,
                            (s_pred != pred).float(),
                            -logp.gather(1, labels[:, None]).flatten(),
                            (pred == labels).float(),
                        ],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(stats).all()
                np.add.at(metrics[j, b], (pos[h0 : h0 + len(q)], flags[q]), stats)
                if b != 0:
                    del logp
            del t_lp, t_p, t_pred, s_lp, s_p, s_pred
        rp.log("teacher-scored", j + 1, len(panel))

    np.save(out / "metrics_bf16.npy", metrics)
    summary = {}
    for b, name in enumerate(profiles):
        summary[name] = {}
        for grp, m in [
            ("assistant", metrics[:, b]),
            ("tool", metrics[:, b, :, [2], :]),
            ("non_tool", metrics[:, b, :, [1], :]),
        ]:
            v = m.reshape(-1, 7).sum(0)
            summary[name][grp] = (
                dict(
                    tokens=int(v[0]),
                    kl_vs_bf16=v[1] / v[0],
                    disagree_vs_bf16=v[2] / v[0],
                    kl_vs_ship=v[3] / v[0],
                    disagree_vs_ship=v[4] / v[0],
                    nll=v[5] / v[0],
                    accuracy=v[6] / v[0],
                )
                if v[0]
                else {}
            )
    save(out / "scores_bf16.json", summary)

    groups, g_idx = np.unique([r["group"] for r in panel], return_inverse=True)
    rng = np.random.default_rng(2026)
    w_boot = rng.multinomial(len(groups), np.repeat(1.0 / len(groups), len(groups)), 10000)

    scopes = [
        ("assistant/all", [0, 1, 2, 3], [1, 2]),
        ("tool/all", [0, 1, 2, 3], [2]),
        ("non_tool/all", [0, 1, 2, 3], [1]),
        ("assistant/1-512", [0], [1, 2]),
        ("assistant/513-2048", [1], [1, 2]),
        ("assistant/2049-4096", [2], [1, 2]),
        ("assistant/4097-8192", [3], [1, 2]),
        ("tool/1-512", [0], [2]),
        ("tool/513-8192", [1, 2, 3], [2]),
        ("tool/4097-8192", [3], [2]),
    ]
    metric_names = ["kl_vs_bf16", "disagree_vs_bf16", "kl_vs_ship", "disagree_vs_ship", "nll", "accuracy"]

    paired = {"by_group": {}}
    for sc_name, p_ix, f_ix in scopes:
        x = metrics[:, :, p_ix][:, :, :, f_ix].sum((2, 3))
        totals = np.zeros((len(groups), len(profiles), 7), dtype=np.float64)
        np.add.at(totals, g_idx, x)
        n_tok = totals[:, 0, 0]
        if n_tok.sum() == 0:
            continue
        boot_n = w_boot @ n_tok
        valid = boot_n > 0
        rec = {"n": int(n_tok.sum()), "groups": int((n_tok > 0).sum())}
        for mi, mname in enumerate(metric_names, 1):
            means = totals[:, :, mi].sum(0) / n_tok.sum()
            mrec = {profiles[b]: float(means[b]) for b in range(len(profiles))}
            for cname, ia, ib in contrasts:
                diff = totals[:, ia, mi] - totals[:, ib, mi]
                ci = np.quantile((w_boot[valid] @ diff) / boot_n[valid], [0.025, 0.975])
                mrec[cname] = [float(means[ia] - means[ib]), float(ci[0]), float(ci[1])]
            rec[mname] = mrec
        paired["by_group"][sc_name] = rec
    save(out / "paired_bf16.json", paired)
    rp.log("completed TRUE BF16-teacher scoring", out)
