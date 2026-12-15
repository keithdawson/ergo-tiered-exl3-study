"""Streamed True BF16-Teacher Evaluation of HawkBearPig/Ergo-EXL3-3.08bpw-v2 (sha=4e6532c07de6).

Double-buffered streams layer-000..063.safetensors (~6.2 GiB/shard, immediately deleting each shard
after its layer finishes — ~12 GiB peak disk!), runs the exact 38-session / 136,446-token dev panel
using exact F32 tok_embeddings and exact BF16 output.weight + F32 norm.weight (matching 3.08 v2's
bf16_exact head), records 63-layer top-8 router overlap vs BF16 teacher, and computes exact paired
source-group bootstrap contrasts (3.08 v2 - 3.25) across BOTH the full panel AND Claude's arm-blind
4-heavy-session-excluded robust set!
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kl_depth_probe import ErgoRMSNorm, SmallCache, layout, pack, process_chunks, rp, save, selection

REPO = "HawkBearPig/Ergo-EXL3-3.08bpw-v2"
REV = "4e6532c07de6f25e4cf09ac5fd71e66265c87825"
OUT = ROOT / "runs/gemini-hbp-308v2-eval"
TMP = Path(os.environ.get("ERGO_308V2_TMP", "cache/ergo-hbp308v2-tmp"))
TEACHER = Path(os.environ.get("ERGO_BF16_TEACHER_DIR", "cache/ergo-bf16-teacher-dev"))
SHIP_325_METRICS = ROOT / "runs/gemini-bf16-rescore/l40-bitswap/metrics_bf16.npy"

# Claude's arm-blind heavy-session filter (>10% of shipped 3.25 tool-KL mass each; ~60% together)
HEAVY_PREFIXES = (
    "omp-fix-storage",
    "codex-fix-cuda",
    "codex-fix-thermistor",
    "agentic-tool_use-5d3a1a64",
)


def download_shard(l: int) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    fn = f"layer-{l:03d}.safetensors"
    dest = TMP / fn
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    part = TMP / f"{fn}.part"
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{fn}"
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ergo-tiered-exl3-lab/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f, length=4 << 20)
            os.replace(part, dest)
            gb = dest.stat().st_size / (1 << 30)
            dt = max(time.monotonic() - t0, 1e-3)
            rp.log(f"downloaded {fn} ({gb:.2f} GiB in {dt:.1f}s = {gb*1024/dt:.0f} MiB/s)")
            return dest
        except Exception as e:
            rp.log(f"retry {attempt+1} downloading {fn}: {e}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to download {fn}")


def is_heavy(doc_id: str) -> bool:
    return any(doc_id.startswith(p) for p in HEAVY_PREFIXES)


@torch.no_grad()
def score_308v2_vs_bf16_and_325(state_path: Path, panel: list[dict], N: int) -> None:
    # Exact BF16 teacher norm + head (ALSO identical to 3.08 v2's bf16_exact head!)
    with safe_open(str(TEACHER / "top_head.safetensors"), framework="pt", device="cuda:0") as f:
        t_norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        t_norm.weight.data = f.get_tensor("norm.weight")
        t_head_t = f.get_tensor("output.weight").T.contiguous()  # [8192, 262144] BF16

    with safe_open(str(TEACHER / "final_hidden.safetensors"), framework="pt", device="cpu") as f:
        h_teacher = f.get_tensor("hidden")  # [N, 8192] F32

    state = np.memmap(state_path, dtype=np.float32, mode="c", shape=(N, 8192))
    # Metrics per (doc, pos[4], flag[3], 5): [count, kl_vs_bf16, dis_vs_bf16, nll, acc]
    m308 = np.zeros((len(panel), 4, 3, 5), dtype=np.float64)

    for j, r in enumerate(panel):
        a = r["offset"]
        flags = r["flags"][1:]
        targets = np.array(r["ids"][1:])
        sel = np.flatnonzero(flags)
        pos = np.searchsorted([512, 2048, 4096], sel + 2)
        for h0 in range(0, len(sel), 384):
            q = sel[h0 : h0 + 384]
            labels = torch.as_tensor(targets[q], device=rp.DEV)

            xt = h_teacher[a + q].to(rp.DEV)
            t_lp = torch.mm(t_norm(xt).bfloat16(), t_head_t, out_dtype=torch.float32).log_softmax(-1)
            t_p = t_lp.exp()
            t_pred = t_lp.argmax(1)

            x = torch.from_numpy(state[a + q]).to(rp.DEV)
            logp = torch.mm(t_norm(x).bfloat16(), t_head_t, out_dtype=torch.float32).log_softmax(-1)
            pred = logp.argmax(1)

            kl = ((t_lp - logp) * t_p).sum(-1)
            stats = (
                torch.stack(
                    [
                        torch.ones_like(kl),
                        kl,
                        (t_pred != pred).float(),
                        -logp.gather(1, labels[:, None]).flatten(),
                        (pred == labels).float(),
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )
            assert np.isfinite(stats).all()
            np.add.at(m308[j], (pos[h0 : h0 + len(q)], flags[q]), stats)
            del t_lp, t_p, t_pred, logp, pred
        rp.log("scored 3.08v2 doc", j + 1, len(panel))

    np.save(OUT / "metrics_308v2_vs_bf16.npy", m308)

    # Load static shipped 3.25 metrics (profile 0 of l40-bitswap metrics_bf16.npy: [doc, prof, 4, 3, 7])
    # columns in m325: [count, kl_bf16, dis_bf16, kl_ship, dis_ship, nll, acc] -> select [0, 1, 2, 5, 6]
    m325_all = np.load(SHIP_325_METRICS)
    m325 = m325_all[:, 0][:, :, :, [0, 1, 2, 5, 6]].copy()
    assert m325.shape == m308.shape, (m325.shape, m308.shape)
    assert np.array_equal(m325[..., 0], m308[..., 0]), "Token count mismatch vs shipped 3.25!"

    # Stack [doc, 2, 4, 3, 5] where 0 = shipped_3.25, 1 = hbp_3.08_v2
    both = np.stack([m325, m308], axis=1)
    names = ["shipped_3.25", "hbp_3.08_v2"]

    scopes = [
        ("assistant/all", [0, 1, 2, 3], [1, 2]),
        ("tool/all", [0, 1, 2, 3], [2]),
        ("non_tool/all", [0, 1, 2, 3], [1]),
        ("assistant/1-512", [0], [1, 2]),
        ("assistant/513-2048", [1], [1, 2]),
        ("assistant/2049-4096", [2], [1, 2]),
        ("assistant/4097-8192", [3], [1, 2]),
        ("tool/1-512", [0], [2]),
        ("tool/513-2048", [1], [2]),
        ("tool/2049-4096", [2], [2]),
        ("tool/513-8192", [1, 2, 3], [2]),
        ("tool/4097-8192", [3], [2]),
    ]
    mnames = ["kl_vs_bf16", "disagree_vs_bf16", "nll", "accuracy"]

    def run_bootstrap(doc_mask: np.ndarray) -> dict:
        sub_panel = [panel[i] for i in range(len(panel)) if doc_mask[i]]
        sub_both = both[doc_mask]
        groups, g_idx = np.unique([r["group"] for r in sub_panel], return_inverse=True)
        rng = np.random.default_rng(2026)
        w_boot = rng.multinomial(len(groups), np.repeat(1.0 / len(groups), len(groups)), 10000)
        out = {}
        for sc_name, p_ix, f_ix in scopes:
            x = sub_both[:, :, p_ix][:, :, :, f_ix].sum((2, 3))
            totals = np.zeros((len(groups), 2, 5), dtype=np.float64)
            np.add.at(totals, g_idx, x)
            n_tok = totals[:, 0, 0]
            if n_tok.sum() == 0:
                continue
            boot_n = w_boot @ n_tok
            valid = boot_n > 0
            rec = {"n": int(n_tok.sum()), "groups": int((n_tok > 0).sum())}
            for mi, mname in enumerate(mnames, 1):
                means = totals[:, :, mi].sum(0) / n_tok.sum()
                diff = totals[:, 1, mi] - totals[:, 0, mi]
                ci = np.quantile((w_boot[valid] @ diff) / boot_n[valid], [0.025, 0.975])
                ratio = float(means[1] / max(means[0], 1e-12))
                rec[mname] = {
                    "shipped_3.25": float(means[0]),
                    "hbp_3.08_v2": float(means[1]),
                    "308v2_over_325": ratio,
                    "308v2_minus_325": [float(means[1] - means[0]), float(ci[0]), float(ci[1])],
                }
            out[sc_name] = rec
        return out

    all_mask = np.ones(len(panel), dtype=bool)
    robust_mask = np.array([not is_heavy(r["id"]) for r in panel], dtype=bool)
    excluded_ids = [r["id"] for r in panel if is_heavy(r["id"])]

    # Per-domain breakdown (assistant + tool)
    by_domain = {}
    for dom in sorted({r["domain"] for r in panel}):
        dm = np.array([r["domain"] == dom for r in panel], dtype=bool)
        d_asst = both[dm][:, :, :, [1, 2]].sum((0, 2, 3))
        d_tool = both[dm][:, :, :, 2].sum((0, 2))
        by_domain[dom] = {
            "sessions": int(dm.sum()),
            "asst_tokens": int(d_asst[0, 0]),
            "asst_kl_325": float(d_asst[0, 1] / max(d_asst[0, 0], 1)),
            "asst_kl_308v2": float(d_asst[1, 1] / max(d_asst[1, 0], 1)),
            "tool_tokens": int(d_tool[0, 0]),
            "tool_kl_325": float(d_tool[0, 1] / max(d_tool[0, 0], 1)) if d_tool[0, 0] else None,
            "tool_kl_308v2": float(d_tool[1, 1] / max(d_tool[1, 0], 1)) if d_tool[1, 0] else None,
        }

    # Per-session tool KL table for full transparency
    per_session = []
    for i, r in enumerate(panel):
        a_s = both[i][:, :, [1, 2]].sum((1, 2))
        t_s = both[i][:, :, 2].sum(1)
        per_session.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "heavy_excluded": bool(is_heavy(r["id"])),
                "asst_tok": int(a_s[0, 0]),
                "asst_kl_325": round(float(a_s[0, 1] / max(a_s[0, 0], 1)), 6),
                "asst_kl_308v2": round(float(a_s[1, 1] / max(a_s[1, 0], 1)), 6),
                "tool_tok": int(t_s[0, 0]),
                "tool_kl_325": round(float(t_s[0, 1] / max(t_s[0, 0], 1)), 6) if t_s[0, 0] else None,
                "tool_kl_308v2": round(float(t_s[1, 1] / max(t_s[1, 0], 1)), 6) if t_s[1, 0] else None,
            }
        )

    report = {
        "model": f"{REPO}@{REV}",
        "baseline": "HawkBearPig/Ergo-EXL3-3.25bpw",
        "teacher": "Amazon-FMR/Ergo-bf16@173c7520",
        "robust_excluded_sessions": excluded_ids,
        "full_panel": run_bootstrap(all_mask),
        "robust_panel": run_bootstrap(robust_mask),
        "by_domain": by_domain,
        "per_session": per_session,
    }
    save(OUT / "comparison_308v2_vs_325_bf16.json", report)
    rp.log("SAVED", OUT / "comparison_308v2_vs_325_bf16.json")


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, N = selection()
    selected = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]

    rows, n_tot = layout(panel, ["hbp_308_v2"])
    assert n_tot == N
    group = rp.plan_chunks(panel, 65536, 8192)
    max_chunk = max(p["z"] - p["a"] for p in group)
    plans = [dict(rows=p["rows"], batches=[[r] for r in p["rows"]], profile="hbp_308_v2", a=p["a"], z=p["z"]) for p in group]

    cfg = AutoConfig.from_pretrained(str(pack))
    cfg._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    progress = OUT / "progress.json"
    ov_path = OUT / "router_overlap_vs_bf16.json"
    files = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-hbp308v2.{ext}" for ext in ("a", "b")]
    state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else dict(layer=-1, chunks_done=[], embedded=False)
    overlaps = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}

    states = [rp.StateFile(f, N, max_chunk) for f in files]
    if not state.get("embedded"):
        off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
        assert dt == "F32"
        emb = np.memmap(pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape))
        for p in group:
            ix, inv = np.unique(np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True)
            states[0].write_host(p["a"], emb[ix][inv])
        states[0].sync()
        del emb
        state["embedded"] = True
        save(progress, state)

    masks = SmallCache(cfg)
    start_l = state["layer"] + 1
    t_all = time.monotonic()

    with ThreadPoolExecutor(max_workers=1) as dl_pool:
        fut = dl_pool.submit(download_shard, start_l) if start_l < 64 else None
        for l in range(start_l, 64):
            shard_path = fut.result()
            fut = dl_pool.submit(download_shard, l + 1) if l + 1 < 64 else None

            t0 = time.monotonic()
            layer = rp.Layer(cfg, l, shard_path)
            route_chunks = {}

            def compute(i, p, h):
                rp.attention_half(layer, masks, h, rows, p, p["a"])
                res = rp.ffn_half(layer, h)
                if not torch.isfinite(h).all():
                    raise ValueError((l, i))
                if l >= 1 and res is not None:
                    route_chunks[i] = res[0]

            process_chunks(
                plans,
                state["chunks_done"],
                states[l % 2],
                states[(l + 1) % 2],
                compute,
                [],
                lambda i: (state["chunks_done"].append(i), save(progress, state)),
                release=torch.cuda.empty_cache,
            )

            # Compute exact top-8 router overlap vs BF16 teacher!
            ov_str = ""
            if l >= 1:
                idx_q = np.concatenate([route_chunks[i] for i in range(len(plans))], axis=0)
                with safe_open(str(TEACHER / f"router/layer-{l:02d}.safetensors"), framework="pt") as tf:
                    idx_t = tf.get_tensor("idx").numpy()
                ov_all = float((idx_t[:, :, None] == idx_q[:, None, :]).any(-1).mean())
                overlaps[str(l)] = round(ov_all, 6)
                save(ov_path, overlaps)
                ov_str = f" ov_bf16={ov_all:.5f}"

            state.update(layer=l, chunks_done=[])
            save(progress, state)
            rp.log(f"3.08v2 layer {l:02d}/63 sec={time.monotonic()-t0:.1f}{ov_str}")

            del layer, route_chunks
            masks.cache.clear()
            torch.cuda.empty_cache()
            # Immediately delete streamed shard so peak disk stays ~12 GiB!
            shard_path.unlink(missing_ok=True)

    for s in states:
        s.f.close()
    # Final hidden state after L63 lives in states[64 % 2] == states[0] == files[0]
    score_308v2_vs_bf16_and_325(files[0], panel, N)
    for f in files:
        f.unlink(missing_ok=True)
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    rp.log(f"COMPLETE in {(time.monotonic()-t_all)/60:.1f} min!")


if __name__ == "__main__":
    main()
