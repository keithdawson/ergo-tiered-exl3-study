"""Streamed Full-Model BF16 Teacher Pass on the Frozen 38-Session Dev Slice (136,574 tokens).

Streams Amazon-FMR/Ergo-bf16 @ 173c7520 ONE ~35 GB shard at a time (double-buffered prefetch
of layer l+1 while the RTX 4090 computes layer l, immediately unlinking finished shards so peak
disk on C: stays <= 75 GB and peak VRAM stays < 12 GB!).

Saved outputs under $ERGO_BF16_TEACHER/ (~13.5 GB total):
  - top_head.safetensors:         norm.weight [8192] F32 + output.weight [262144, 8192] BF16
  - final_hidden.safetensors:     hidden [136574, 8192] F32 (exact BF16 teacher pre-norm final state)
  - router/layer-01..63.safetensors:
        logits  [136574, 256] BF16  (exact raw BF16 router logits before sigmoid/bias)
        idx     [136574, 8]   U8    (exact BF16 teacher top-8 expert IDs)
        w       [136574, 8]   F32   (exact BF16 teacher top-8 routing weights)
  - teacher_scores.json:          exact BF16 teacher NLL & top-1 accuracy on dev (assistant/tool/non-tool)
  - design.json & progress.json:  resumable layer-by-layer checkpoint metadata

Run with:
  .\\venvs\\ergo-route\\Scripts\\python.exe -u tools\\gemini_bf16_teacher_pass.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import BASE, REV, UA, Bf16Source
from kl_depth_probe import (
    ErgoRMSNorm,
    SmallCache,
    layout,
    pack,
    process_chunks,
    rp,
    save,
    selection,
)

OUT = Path(os.environ.get("ERGO_BF16_TEACHER", "./scratch/ergo-bf16-teacher-dev"))
SHARD_TMP = OUT / "shards-tmp"
ROUTER_DIR = OUT / "router"
STATE_FILES = [Path(os.environ.get("ERGO_STATE_DIR", "./scratch/state")) / f"gemini-bf16-teacher.{ext}" for ext in ("a", "b")]
N_EXP = 256


def download_shard(src: Bf16Source, shard: str, dest: Path, workers: int = 8) -> Path:
    """Download one full BF16 safetensors shard via parallel 32 MiB HTTP range requests (resumable)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Determine exact file size via HEAD on signed CDN URL (or header max offset)
    base, hdr = src.header(shard)
    total_bytes = base + max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
    if dest.exists() and dest.stat().st_size == total_bytes:
        return dest

    tmp = dest.with_suffix(".partial")
    chunk_size = 32 * 1024 * 1024  # 32 MiB chunks
    spans = [(o, min(total_bytes, o + chunk_size)) for o in range(0, total_bytes, chunk_size)]

    t0 = time.monotonic()
    with open(tmp, "wb") as f:
        f.truncate(total_bytes)

    lock = threading.Lock()
    done_bytes = [0]

    def fetch_chunk(span: tuple[int, int]) -> None:
        a, b = span
        data = src._range(shard, a, b)
        with open(tmp, "r+b") as f:
            f.seek(a)
            f.write(data)
        with lock:
            done_bytes[0] += len(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_chunk, sp) for sp in spans]
        for fut in futs:
            fut.result()

    assert tmp.stat().st_size == total_bytes, (tmp.stat().st_size, total_bytes)
    tmp.replace(dest)
    dt = time.monotonic() - t0
    mbps = (total_bytes / 1e6) / max(dt, 1e-3)
    print(f"  [prefetch] {shard} ({total_bytes/1e9:.2f} GB) in {dt:.1f}s ({mbps:.0f} MB/s)", flush=True)
    return dest


class Bf16Layer:
    """One BF16 decoder layer: dense/attention/router weights on GPU; routed experts streamed
    one expert at a time (128 MiB/expert) directly from the memory-mapped NVMe shard!
    """

    def __init__(self, config, idx: int, shard_path: Path):
        from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer

        self.idx = idx
        self.sparse = config.mlp_layer_types[idx] != "dense"
        self.lt = config.layer_types[idx]
        self.shard_path = shard_path
        self._sf = safe_open(str(shard_path), framework="pt", device="cpu")
        p = f"layers.{idx}."

        def g_gpu(key: str) -> torch.Tensor:
            return self._sf.get_tensor(key).to(rp.DEV)

        sd = {
            "input_layernorm.weight": g_gpu(p + "attention_norm.weight"),
            "post_attention_layernorm.weight": g_gpu(p + "post_attention_norm.weight"),
            "pre_feedforward_layernorm.weight": g_gpu(p + "ffn_norm.weight"),
            "post_feedforward_layernorm.weight": g_gpu(p + "post_ffn_norm.weight"),
            "attention_residual_gate.weight": g_gpu(p + "post_attention_residual.scale"),
            "feedforward_residual_gate.weight": g_gpu(p + "post_ffn_residual.scale"),
            # Verified [out, in] in Amazon-FMR/Ergo-bf16 (no transpose):
            "self_attn.qkv_proj.weight": g_gpu(p + "attention.wqkv.weight"),
            "self_attn.o_proj.weight": g_gpu(p + "attention.wo.weight"),
            "self_attn.q_norm.weight": g_gpu(p + "attention.q_norm.weight"),
            "self_attn.k_norm.weight": g_gpu(p + "attention.k_norm.weight"),
        }
        if self.sparse:
            # Verified [in, out] in Ergo checkpoints (weights.py:728) -> transpose for nn.Linear!
            sd.update(
                {
                    "mlp.gate.linear.weight": g_gpu(p + "feed_forward.gate_kernel").T.contiguous().float(),
                    "mlp.gate.e_score_correction_bias": g_gpu(p + "feed_forward.router_bias"),
                    "mlp.experts.post_expert_norm.weight": g_gpu(p + "feed_forward.expert_output_norm.scale"),
                    "mlp.shared_experts.up_proj.weight": g_gpu(p + "feed_forward.shared_up_proj").T.contiguous(),
                    "mlp.shared_experts.down_proj.weight": g_gpu(p + "feed_forward.shared_down_proj").T.contiguous(),
                    "mlp.shared_experts.norm.weight": g_gpu(p + "feed_forward.shared_expert_output_norm.scale"),
                }
            )
            self._up_slice = self._sf.get_slice(p + "feed_forward.up_proj")
            self._dn_slice = self._sf.get_slice(p + "feed_forward.down_proj")
        else:
            # Verified [out, in] in Amazon-FMR/Ergo-bf16 (no transpose):
            sd.update(
                {
                    "mlp.up_proj.weight": g_gpu(p + "feed_forward.up.weight"),
                    "mlp.down_proj.weight": g_gpu(p + "feed_forward.down.weight"),
                }
            )
            self._up_slice = None
            self._dn_slice = None

        with torch.device("meta"):
            mod = ErgoDecoderLayer(config, idx)
        res = mod.load_state_dict(sd, strict=False, assign=True)
        allowed = {"mlp.experts.up_proj", "mlp.experts.down_proj"} if self.sparse else set()
        assert set(res.missing_keys) <= allowed and not res.unexpected_keys, res
        mod.eval()
        self.m = mod

    def expert_weights(self, e: int):
        # Directly slice single expert [8192, 4096] & [4096, 8192] BF16 from NVMe mmap -> GPU
        up = self._up_slice[e].to(rp.DEV, non_blocking=False)
        dn = self._dn_slice[e].to(rp.DEV, non_blocking=False)
        return up, dn

    def close(self) -> None:
        self._up_slice = None
        self._dn_slice = None
        self._sf = None


@torch.no_grad()
def bf16_ffn_half(L: Bf16Layer, h: torch.Tensor, sub: int = 16384):
    """Bit-exact match to rp.ffn_half (chunked by sub=16384), capturing raw router logits too!"""
    m = L.m
    n = h.shape[0]
    if not L.sparse:
        for s0 in range(0, n, sub):
            s1 = min(n, s0 + sub)
            x = m.pre_feedforward_layernorm(h[s0:s1]).to(rp.BF16)
            y = m.post_feedforward_layernorm(m.mlp(x).float())
            h[s0:s1] = m.feedforward_residual_gate(y, h[s0:s1])
        return None

    x = m.pre_feedforward_layernorm(h).to(rp.BF16)
    logits_list, idxs, ws = [], [], []
    for s0 in range(0, n, sub):
        s1 = min(n, s0 + sub)
        lg, w_sub, idx_sub = m.mlp.gate(x[s0:s1])
        logits_list.append(lg.to(torch.bfloat16).cpu())
        idxs.append(idx_sub)
        ws.append(w_sub)
    idx, w = torch.cat(idxs), torch.cat(ws)
    routed = rp.routed_experts(L, x, idx, w)
    for s0 in range(0, n, sub):
        s1 = min(n, s0 + sub)
        y = routed[s0:s1] + m.mlp.shared_experts(x[s0:s1])
        y = m.post_feedforward_layernorm(y.float())
        h[s0:s1] = m.feedforward_residual_gate(y, h[s0:s1])
    del routed, x
    return (
        torch.cat(logits_list, dim=0),
        idx.to(torch.uint8).cpu(),
        w.float().cpu(),
    )


@torch.no_grad()
def score_teacher(final_path: Path, top_path: Path, panel: list[dict], N: int) -> None:
    """Compute exact BF16 teacher NLL & top-1 accuracy on dev (and verify finite logits)."""
    with safe_open(str(top_path), framework="pt", device="cuda:0") as f:
        norm = ErgoRMSNorm(8192, eps=1e-12).to(rp.DEV)
        norm.weight.data = f.get_tensor("norm.weight")
        head_t = f.get_tensor("output.weight").T.contiguous()  # [8192, 262144] BF16

    with safe_open(str(final_path), framework="pt", device="cpu") as f:
        h_slice = f.get_slice("hidden")
        metrics = np.zeros((len(panel), 4, 3, 3), dtype=np.float64)  # [n, nll, acc]
        for j, r in enumerate(panel):
            a = r["offset"]
            flags = r["flags"][1:]
            targets = np.array(r["ids"][1:])
            sel = np.flatnonzero(flags)
            pos = np.searchsorted([512, 2048, 4096], sel + 2)
            for h0 in range(0, len(sel), 384):
                q = sel[h0 : h0 + 384]
                labels = torch.as_tensor(targets[q], device=rp.DEV)
                x = torch.stack([h_slice[int(a + qi)] for qi in q]).to(rp.DEV)
                logits = torch.mm(norm(x).bfloat16(), head_t, out_dtype=torch.float32)
                logp = logits.log_softmax(-1)
                pred = logp.argmax(1)
                stats = (
                    torch.stack(
                        [
                            torch.ones(len(q), device=rp.DEV),
                            -logp.gather(1, labels[:, None]).flatten(),
                            (pred == labels).float(),
                        ],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(stats).all()
                np.add.at(metrics[j], (pos[h0 : h0 + len(q)], flags[q]), stats)
                del logits, logp

    summary = {}
    for grp, m in [("assistant", metrics), ("tool", metrics[:, :, [2], :]), ("non_tool", metrics[:, :, [1], :])]:
        v = m.reshape(-1, 3).sum(0)
        summary[grp] = {"tokens": int(v[0]), "nll": float(v[1] / v[0]), "accuracy": float(v[2] / v[0])}
    save(OUT / "teacher_scores.json", summary)
    print("BF16 Teacher Dev Scores:", json.dumps(summary, indent=2), flush=True)


def shard_for_layer(src: Bf16Source, l: int) -> str:
    return src.shard_of(f"layers.{l}.attention_norm.weight")


@torch.no_grad()
def main() -> None:
    dry = "--dry" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    SHARD_TMP.mkdir(parents=True, exist_ok=True)
    ROUTER_DIR.mkdir(parents=True, exist_ok=True)

    panel, N = selection()
    selected = json.loads((ROOT / "runs/depth-a/design.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in panel] == [r["id"] for r in selected["panel"]]

    src = Bf16Source(OUT / "cache", chunk_mib=32, workers=8)
    layer_shards = [shard_for_layer(src, l) for l in range(64)]
    top_shard = src.shard_of("output.weight")
    assert top_shard == src.shard_of("norm.weight") == src.shard_of("tok_embeddings.weight")

    if dry:
        print(f"Dry-run OK! N={N} tokens, top_shard={top_shard}, L0={layer_shards[0]}, L1={layer_shards[1]}, L63={layer_shards[63]}")
        return

    config = AutoConfig.from_pretrained(str(pack))
    config._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    rows, n = layout(panel, ["teacher"])
    assert n == N
    group = rp.plan_chunks(panel, 65536, 8192)
    plans = [dict(rows=p["rows"], batches=[[r] for r in p["rows"]], profile="teacher", a=p["a"], z=p["z"]) for p in group]
    max_chunk = max(p["z"] - p["a"] for p in group)

    design = dict(revision=REV, N=N, panel=selected["panel"], top_shard=top_shard)
    marker = OUT / "design.json"
    progress = OUT / "progress.json"
    if marker.exists():
        assert json.loads(marker.read_text(encoding="utf-8")) == design
    else:
        save(marker, design)
    state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else dict(layer=-1, embedded=False, top_saved=False)

    # 1. Fetch top shard once to extract exact BF16 output.weight + norm.weight (and embed tokens)
    top_saved_path = OUT / "top_head.safetensors"
    states = [rp.StateFile(f, n, max_chunk) for f in STATE_FILES]

    if not state.get("top_saved") or not state.get("embedded"):
        top_local = download_shard(src, top_shard, SHARD_TMP / top_shard, workers=8)
        if not state.get("top_saved"):
            with safe_open(str(top_local), framework="pt", device="cpu") as f:
                save_file(
                    {
                        "norm.weight": f.get_tensor("norm.weight").contiguous(),
                        "output.weight": f.get_tensor("output.weight").contiguous(),
                    },
                    str(top_saved_path.with_suffix(".partial")),
                )
            top_saved_path.with_suffix(".partial").replace(top_saved_path)
            state["top_saved"] = True
            save(progress, state)
        if not state.get("embedded"):
            off, dt, shape = rp.tensor_region(top_local, "tok_embeddings.weight")
            assert dt == "F32"
            emb = np.memmap(top_local, dtype=np.float32, mode="r", offset=off, shape=tuple(shape))
            for p in group:
                ix, inv = np.unique(np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True)
                states[0].write_host(p["a"], emb[ix][inv])
            states[0].sync()
            del emb
            state["embedded"] = True
            save(progress, state)
        top_local.unlink(missing_ok=True)
        print("Saved top_head.safetensors, embedded tokens, and deleted top shard.", flush=True)

    # 2. Double-buffered layer-by-layer streaming L0..L63!
    masks = SmallCache(config)
    start_l = state["layer"] + 1
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    pending: dict[int, Future] = {}

    def queue_layer(l: int) -> None:
        if 0 <= l < 64 and l not in pending:
            sh = layer_shards[l]
            pending[l] = prefetch_pool.submit(download_shard, src, sh, SHARD_TMP / sh, 8)

    if start_l < 64:
        queue_layer(start_l)

    t_all = time.monotonic()
    for l in range(start_l, 64):
        t0 = time.monotonic()
        shard_path = pending.pop(l).result()
        # Immediately start prefetching layer l+1 in background while 4090 runs layer l!
        queue_layer(l + 1)

        layer = Bf16Layer(config, l, shard_path)
        chunk_logits, chunk_idx, chunk_w = [None] * len(plans), [None] * len(plans), [None] * len(plans)

        def compute(i, p, h):
            rp.attention_half(layer, masks, h, rows, p, p["a"])
            res = bf16_ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if res is not None:
                chunk_logits[i], chunk_idx[i], chunk_w[i] = res

        def commit(i):
            pass

        process_chunks(
            plans,
            [],
            states[l % 2],
            states[(l + 1) % 2],
            compute,
            [],
            commit,
            release=torch.cuda.empty_cache,
        )

        # Save per-layer BF16 router logits + top-8 IDs/weights & live L1 sanity check against shipped 3.25!
        if l >= 1:
            all_logits = torch.cat(chunk_logits, dim=0)
            all_idx = torch.cat(chunk_idx, dim=0)
            all_w = torch.cat(chunk_w, dim=0)
            assert all_logits.shape == (N, N_EXP) and all_idx.shape == (N, 8)
            r_dest = ROUTER_DIR / f"layer-{l:02d}.safetensors"
            save_file(
                {"logits": all_logits.contiguous(), "idx": all_idx.contiguous(), "w": all_w.contiguous()},
                str(r_dest.with_suffix(".partial")),
            )
            r_dest.with_suffix(".partial").replace(r_dest)

            # Live L1 sanity check against shipped 3.25 dev capture (catches any transpose bug immediately!)
            if l == 1:
                ship_files = sorted((ROOT / "runs/depth-a").glob("input-01-*.safetensors"))
                if ship_files:
                    from safetensors.torch import load_file
                    s_idx = torch.cat([load_file(str(sf))["idx"] for sf in ship_files])
                    ov = float((s_idx[:, :, None] == all_idx[:, None, :]).any(-1).float().mean())
                    print(f"  [L1 SANITY CHECK] BF16 vs shipped-3.25 top-8 overlap = {ov:.5f}", flush=True)
                    assert ov > 0.90, f"L1 overlap too low ({ov:.5f}) — check tensor orientation!"
            del all_logits, all_idx, all_w

        layer.close()
        del layer
        masks.cache.clear()
        torch.cuda.empty_cache()

        # Delete finished 35 GB shard immediately to keep disk lean!
        shard_path.unlink(missing_ok=True)
        state["layer"] = l
        save(progress, state)
        rp.log(
            f"BF16 teacher layer {l:02d}/63 done in {time.monotonic()-t0:.1f}s "
            f"(elapsed {(time.monotonic()-t_all)/60:.1f}m, peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB)"
        )
        torch.cuda.reset_peak_memory_stats()

    prefetch_pool.shutdown(wait=True)
    for s in states:
        s.f.close()

    # 3. Export final hidden states (in STATE_FILES[0] since 64 % 2 == 0) to final_hidden.safetensors
    final_path = OUT / "final_hidden.safetensors"
    if not final_path.exists():
        mm = np.memmap(STATE_FILES[0], dtype=np.float32, mode="r", shape=(N, 8192))
        save_file({"hidden": torch.from_numpy(np.array(mm, copy=True))}, str(final_path.with_suffix(".partial")))
        final_path.with_suffix(".partial").replace(final_path)
        del mm
        print(f"Saved exact BF16 teacher final hidden states to {final_path}", flush=True)

    # 4. Score BF16 teacher NLL & accuracy and clean up state files
    score_teacher(final_path, top_saved_path, panel, N)
    for f in STATE_FILES:
        if f.exists():
            f.unlink()
    print(f"=== STREAMED BF16 TEACHER PASS COMPLETE in {(time.monotonic()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
