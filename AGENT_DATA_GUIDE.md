# Agent Data Guide — `ergo-tiered-exl3-study`

This guide is structured for automated research / coding agents (e.g., on RunPod) working with our Ergo EXL3 calibration, BF16 pilot, splice-KL, bit-swap, and EP4/CPU placement datasets.

**Privacy / safety guarantee:** This repository contains **aggregate data only** (routing mass tensors, per-expert error metrics, KL/accuracy summaries, `(63, 256)` bit-width schedules, placement masks, charts, and scripts). It contains **no** model weights, **no** raw conversations/prompts, and **no** per-token traces.

---

## 1. Quick Verification (CPU-only, Python 3.11 + NumPy)

```bash
python -m pip install numpy
python scripts/analyze_routes.py                      # Reproduces 5.5M-token v2 routing table
python scripts/kl_budget_check.py                     # Reproduces 26.6x L60/L1 proof & equal-byte DP frontier
python scripts/inspect_study.py                       # Prints pilot-192, bit-swap, early-splice, and EP4 tables
```

---

## 2. Repository Map & Data Schemas

### `data/routing/v2/` (and `v1/`) — 5.5M-Token Routing Exposure
- `routes.npz` (`allow_pickle=False`):
  - `domains`: `(90,)` str — domain names (38 keep/protected, 52 contrast).
  - `keep`: `(90,)` bool — `True` for engineering, RE/Ghidra, HDL, CUDA, embedded, agentic coding/tool-use, and 8 protected languages (incl. Japanese).
  - `mass`: `(63, 90, 2, 256)` float64 — summed top-8 gate weights per routed layer (`1..63`), domain, split (`0=fit`, `1=within-fit holdout`), and expert (`0..255`).
  - `tool_mass`: `(63, 2, 256)` float64 — summed gate weights on marked tool-call spans (`8,473` tokens).
  - `tool_tokens`: `(2,)` int64 — token counts per split.
- `summary.csv`, `domains.csv`: Held-out routing exposure across tail sizes `32, 64, 96, 128`.
- `fit.json`, `eval.json`, `baseline.json`: Manifests & baseline NLL/PPL (`v2` fit `ppl = 2.801`). The separate **877,611-token `eval` set remains untouched**.

### `data/pilot-192/` — Real BF16 Expert Quantization Measurements (`exllamav3 @ b1adc573`, `mul1`)
- Scope: **192 real BF16 experts** (16/layer across 12 layers: `L1, 3, 4, 5, 7, 16, 19, 35, 39, 40, 60, 63`), `25.78 GB` BF16 source, calibrated on `fit` hidden states and scored on independent `dev` engineering/tool-call sessions.
- `layers.csv`: Per-layer median & gated RMS summaries for each tested `(up_bits, down_bits)` pair (`shipped`, `ship_up_d3`, `ship_up_d2`, `u2d2`, `u2d3`, `u3d2`, `u3d3`, plus `u3d4`, `u4d3`, `u4d4` on late layers).
- `summary.json`: Layer-indexed structured summary.
- `experts/l{LL}e{EEE}.json` (192 files): Individual expert records with keys:
  - `layer` (1-based), `expert` (`0..255`), `native` (`[u, d]` in HBP `3.25bpw`), `fit`/`dev`/`tool` token counts, `tag` (`random` / `hot` / `cold` / `tool`), and `scores[variant] = {relative_rms, gated_sse, gated_ref, tool_sse, tool_ref}`.

### `data/early-splice/` — Full 64-Layer Forward Splice Test (L1, L3, L4)
- Scope: Spliced 48 real re-encoded BF16 `down` matrices across `L1`, `L3`, `L4` (16/layer) into the full 64-layer forward pass (`48,748` assistant tokens, `16,044` tool tokens, matched chunks, exact `0.0` repeat drift).
- Arms: `baseline` (unchanged HBP 3.25), `repeat` (identical repeat sanity check), `control_d3` (re-encoded 3-bit `down`), `candidate_d2` (re-encoded 2-bit `down`).
- `scores.json`: Aggregate KL, top-1 disagreement, NLL, accuracy for `assistant`, `tool`, `non_tool`.
- `paired.json`: Cluster-bootstrapped 95% CIs across 36 document groups (`d2_minus_d3`, `d2_minus_hbp`).
- `overlaps.json`: Per-layer top-8 routing overlap across layers `1..63`.
- `design.json`: Panel metadata, SHA256 hashes of spliced matrices & probe code.

### `data/cross-forward/` — Whole-Layer Equal-Byte L1 vs L40 A/B (`1,472 MiB` saved per arm)
- Scope: Full-layer real BF16 splices (`L1: 2/3 -> 2/2`, `L40: 4/4 -> 2/2`) across three equal-byte allocations (`less_early`: 80 L1 / 72 L40; `middle`: 160 L1 / 52 L40; `more_early`: 240 L1 / 32 L40) on the 38-session (`48,748` assistant / `16,044` tool token) panel.
- `plan.json`: Exact expert indices compressed in L1 and L40 for each arm.
- `scores.json` & `paired.json`: Aggregate KL, NLL, accuracy, top-1 disagreement, and cluster-bootstrapped 95% CIs across overall and context-length bins (`1-512`, `513-2048`, `2049-4096`, `4097-8192`).
- `overlaps.json`: Per-layer top-8 routing overlap (`L1..L63`), showing `L2` overlap drop from `0.9955` (`less_early`) to `0.9855` (`more_early`).
- `local_sse.json`: Per-expert local BF16 `shipped` vs `converted` RMS/SSE for all 240 L1 + 72 L40 matrices plus arm totals.
- `design.json`: Panel metadata and SHA256 hashes of spliced matrices & probe scripts.

### `data/l10-l40-union/` — Pristine-Hessian `v2` Paired L10 + L40 224-Expert Same-Width Union A/B (`1,536 MiB` saved/arm)
- **Status:** Replaced provisional `v1` with clean pristine-Hessian `v2` (`H.clone()` verified bit-identical width-order invariant `4->2 == 2->4`, `exact 0.000000 repeat drift`).
- Scope: Eliminates calibration/re-encoding drift by re-encoding the exact same 224-expert union (`160` L10 `3/3` + `64` L40 `4/4`) as `fresh_native`, then substituting clean `2/2` experts into that same baseline (`balanced`: 64/64; `fixed_128`: 128/32; `aggressive`: 160/16). **`balanced` won unanimously across all KL, NLL, and accuracy slices.**

### `data/placement-v2/` — Dual-Socket NUMA Mirrored vs Sharded True Step p95 & Tool-Weighted Energy Check
- `numa_step_p95.csv`: End-to-end 63-layer step latency (mean & true step p95 across 1,024 batches) comparing `ideal_pool900`, `mirrored_dyn`, `sharded_stat`, and `single_sock` (`450 GB/s + 88 cores`) across `66 / 67 / 68 / 72 / 76 GiB/GPU`.
- `energy_with_tool_30.csv`: Zero-leak `gate²` vs `P_e` with explicit 30% fit tool-mass weighting across `k = 2, 3, 4, 6, 8` of 16 experts/layer.
- `plan.json`, `scores.json`, `paired.json`: Direct `KL(fresh_native || arm)`, `KL(shipped || arm)`, NLL, accuracy, top-1 disagreement (overall & `1-512 .. 4097-8192`), and 10,000-draw paired source-group 95% CIs.
- `overlaps.json`: Per-layer top-8 routing overlap vs both `shipped` and `fresh_native`.
- `local_sse.json`: Per-expert local BF16 `shipped`, `fresh_native`, and `u2d2` metrics for all 224 experts + arm totals.

### `data/energy-ranking/` — Zero-Leak Output Energy (`P_e`) vs `gate²` on 192-Expert Pilot
- `experts.csv`, `summary.json`: Fit-only `gate²` and `P_e = Σ g² · mean(y_shipped²)` (equal-domain and raw token weighted, zero dev leak) evaluated on independent dev incremental SSE (`u2d2 - fresh_native` and `u2d2 - shipped`) at `k = 4, 6, 8` of 16 experts/layer.

### `data/placement-2m/` — 2M-Context Floor & Realistic Hardware Overhead Placement Stress Test
- `summary.csv`, `memory.csv`, `masks.npz`: Mean & p95 service times, worst excess layers, and exact `(63, 256)` CPU masks across `62 / 68 / 72 / 76 / 78 GiB/GPU`, comparing `flexible`, `c12_marginal`, `base72_plus_any`, and `base68_plus_any` under width-scaled CPU decode, `0–50 µs` dispatch floors, and single-socket (`450 GB/s`) vs split-socket (`900 GB/s`) bandwidth.

### `data/depth-a/` — Synthetic Depth-Weighting Probe
- Scope: Controlled synthetic perturbation injected across layer bands (`uniform`, `half_q1..q4`, `half_global`, `half_sliding`, `half_first4`, `half_sliding_matched`) on the same 36-group panel.
- `scores.json`, `bands.json`: KL, disagreement, NLL, accuracy, and 95% CIs vs `uniform`.
- **Important caveat:** `depth-a` used synthetic noise (not real EXL3 error) and its `repeat` arm had nonzero `0.00324` KL due to chunking differences fixed in `early-splice`. Treat `depth-a` as a directional sensitivity sanity check, not a substitute for real-weight splice KL.

### `data/check-290/` — Equal-Byte Bit-Swap Curve & CPU/GPU Exception Simulation
- `pilot.csv`: 48 real BF16 experts across `L35, L40, L60` held at **exact `1,112 MiB` (`2.896 bpw`)**. Columns: `promoted, n22, n33, n44, MiB, rms, tool_rms, power_vs_base, tool_power_vs_base, delta_L35, delta_L40, delta_L60` showing the U-shaped optimum at 5–8 swaps (`-16.8%` dev SSE, `-41.5%` tool SSE).
- `schedules.json`: Pair histograms and proxy scores for 8 candidate global schedules (`native`, `force44`, `force_any4`, `K3`, `impact`, `limited`, `already`, `K4`).
- `summary.csv` & `layers.csv`: All 12,096 `(mode, cap, case, layer)` CPU-vs-GPU overlap simulations replaying actual recorded top-8 routes under `C1T1`, `C2T1`, `C1T9`, `C2T9`, `C8T9` at `72 / 76 / 78 / 80 GiB/GPU` routed caps.
  - **Caveat:** Uses analytical bandwidth (`900 GB/s` aggregate CPU, `1,500 GB/s` per GPU) plus desktop-derived Zen 5 decode timings — **not** physical target-server kernel timings.

### `data/ep4-replay/` — Exact `(63, 256)` Candidate Bit Schedules & EP4 Placement Maps
- `2.75.npz`, `2.82.npz`, `2.9.npz` (`allow_pickle=False`):
  - `u`, `d`: `(63, 256)` int32 — exact `up` and `down` EXL3 bit widths for every expert in every routed layer (`0..62` corresponds to model layers `1..63`).
  - `balanced`, `anti`: `(63, 256)` int64 — EP4 rank assignment (`0..3`) for baseline balanced placement vs co-activation anti-affinity 2-opt permutation.
  - `{balanced,anti}_{72,76}_{density,minimax}`: `(63, 256)` bool — CPU-offloaded expert mask (`True` = CPU sidecar, `False` = GPU VRAM) under 72 or 76 GiB/GPU routed caps.
- `replay.json`: Mean and p95 collision rates, busiest-GPU active experts, and CPU stall microseconds across `C1T1`, `C2T1`, `C1T9`, `C2T9`, `C8T9`.

### `data/overnight-l40-bitswap/`, `data/overnight-early5-cascade/`, `data/overnight-bf16-midlate/` — Dec 14 Overnight GPU Validation Suite
- `data/overnight-l40-bitswap/`: Whole-layer `L40` (all 256 experts) equal-byte `3.00 bpw` (`6,144 MiB`) bit-swap experiment comparing `uniform_33`, `three_bucket_64`, `three_bucket_96`, `two_bucket_128`, and `asym_43` against `fresh_44` (`plan.json`, `scores.json`, `paired.json`, `local_experts.csv`, `overlap_trajectory.csv`).
- `data/overnight-early5-cascade/`: 5-layer simultaneous early cascade test (`L1, L3, L4, L5, L7` down-only → `2/2` at `64`, `96`, `128`/layer vs `fresh_native`; `plan.json`, `scores.json`, `paired.json`, `overlap_trajectory.csv`).
- `data/overnight-bf16-midlate/`: 96 new BF16 experts across the 6 previously unmeasured blind-spot layers (`L24, L28, L32, L48, L52, L56`, all 7 widths `2/2..4/4` per expert; `plan.json`, `summary.csv`, `summary.json`, `experts/l{ll}e{eee}.json`). Combine with `data/pilot-192/` for the full 18-layer / 288-expert BF16 depth curve.
- `data/placement-v2/dspark_ring_kv.csv`: 48-row TP4 KV layout sweep for the bounded 32K DSpark circular ring optimization (`docs/DSPARK_32K_RING_OPTIMIZATION.md`).

### `data/buy-sell-map/` & `data/hbp-308v2-bf16-eval/` — Empirical Per-Bit Buy/Sell Map & Published `3.08 v2` BF16 Eval
- Companion document: [`docs/CLAUDE_BUY_SELL_MARGIN_MAP.md`](docs/CLAUDE_BUY_SELL_MARGIN_MAP.md) & [`charts/buy-sell-margin-map.png`](charts/buy-sell-margin-map.png) (rendered via `tools/render_buy_sell_chart.py`).
- `data/buy-sell-map/`:
  - `local_moves.csv`: Per-expert single-bit buy/sell `ΔE` moves across all **364 BF16-measured experts (28 layers: 18 stratified + 10 margin)**.
  - `per_layer_moves.json`: Per-layer medians, 95% CIs, and sample counts for every single-bit move (`3/3->2/3`, `2/3->2/2`, `3/3->3/2`, `4/3->3/3`, `3/4->3/3`, `4/4->3/4`, `4/4->4/3`), keeping stratified and margin layers strictly separated.
  - `splice_prices.json`: Unified robust & full `KL(BF16 || arm)` splice price table across `E5`, `Stage 1A`, `Stage 1B`, and `Stage 3`, including the re-encode lottery control (`±0.0003`) and local→KL exchange rates (`~0.05–0.06`).
  - `router_325_vs_308.json`: Exact all-token top-8 router overlap vs exact BF16 across 29 layers for both shipped `3.25` and `HawkBearPig/Ergo-EXL3-3.08bpw-v2` (`3.08 v2` leads 28/29 layers by `+0.7–1.0 pp`).
  - `sell_summary.json` & `survey_up_down_ratio.json`: Untouched `3.08 v2` sell/buy GiB inventory and 63-layer cross-check against `depth.csv` (`ρ = +0.86`).
- `data/hbp-308v2-bf16-eval/`:
  - `comparison_308v2_vs_325_bf16.json` & `router_overlap_vs_bf16.json`: Full streamed BF16-teacher evaluation of `HawkBearPig/Ergo-EXL3-3.08bpw-v2 @ 4e6532c0` vs `3.25` (`tools/gemini_eval_hbp_308v2.py`) across the 38-session dev panel (full + arm-blind robust + domain + context-length bands).
- **Note on `L40 e155` (Hawk's `l40_tool_choice.json` outlier):** Ranked `246/256` (cold) in fit `agentic_tool_use` vs `9/256` (`1,107` tokens) on our dev panel (`+45.74` local tool SSE in `data/l10-l40-union/local_sse.json`). End-to-end against exact BF16 (`data/wave3-bf16-rescore/l10-l40-combined/paired_bf16.json`), `hawk_C_minus_B` was flat (`Asst +0.000016` CI `[−0.000070, +0.000136]`, `tool/513–8192 +0.000021` CI `[−0.000075, +0.000104]`), and on the fresh 662k-token external sweep (`data/wave3-broad-tool-sweep/subslice_routing.npz`), `L40 e155` ranked `186–250/256` across all 7 slices (`248/256` overall) — confirming a dev-panel corpus quirk rather than a universal tool backbone.

### `data/hbp-reference/`
- `recipe-3.25bpw.json`: Copy of `HawkBearPig/Ergo-EXL3-3.25bpw` (`7bdc9cac`) `tools/recipe.json` used as the exact baseline layer weights and native `(u, d)` widths for offline reproduction.
- `widths-3.08bpw-v2.json`: Exact `(63, 256)` integer `(u, d)` width arrays for `HawkBearPig/Ergo-EXL3-3.08bpw-v2` (`4e6532c0`, `385.000 GiB` routed trellis, `3.0556` mean routed bpw) used directly by `tools/allocate_ergo.py --base 3.08v2`.

### `tools/allocate_ergo.py` — Standalone Size-Picking & RunPod-Override Allocator
- NumPy-only, zero private local paths — runs directly inside a fresh clone of this repo on `data/`.
- Supports any `--target-gib` / `--target-bpw`, `--max-pairs 2|3|9`, `--mode pure-vram` or `--mode hybrid-ep4 --gpu-cap-gib <GiB>` (with co-activation anti-affinity EP4 ranks + minimax CPU eviction + optional `--restore-cpu-to-base`), and drop-in RunPod overrides (`--layer-weights`, `--move-prices`, `--extra-traffic`, `--down-proxy`, `--envelope`). Run `python tools/allocate_ergo.py --dump-templates <dir>` to inspect the exact override JSON schemas.

### `tools/` & Companion Repositories
- [`tools/README.md`](tools/README.md): All 23 lab scripts (selective BF16 HTTP range-request fetcher `fetch_ergo_bf16_experts.py`, `exllamav3` pilot encoder `pilot_codec.py`, `splice_probe.py`, `cross_forward.py`, `plan_tiered_exl3.py`, `check_290.py`, `ep4_replay.py`, and plotting scripts), with Windows scratch paths parameterized via env vars for Linux/RunPod.
- Companion routing & corpus repo: [`keithdawson/ergo-calibration`](https://github.com/keithdawson/ergo-calibration)
- Runtime integration branches: [`hyperflare-inference@ergo-tiered-exl3`](https://github.com/keithdawson/hyperflare-inference/tree/ergo-tiered-exl3) · [`hyperflare-recipes@ergo-tiered-exl3`](https://github.com/keithdawson/hyperflare-recipes/tree/ergo-tiered-exl3)

---

## 3. Minimal Python Snippets for RunPod Agents

### Load a candidate `(63, 256)` bit-width schedule directly
```python
import numpy as np
z = np.load("data/ep4-replay/2.9.npz", allow_pickle=False)
u, d = z["u"], z["d"]               # shape (63, 256), values in {2, 3, 4}
rank_anti = z["anti"]               # EP4 rank 0..3 per expert
cpu_mask = z["anti_76_minimax"]     # True = CPU sidecar at 76 GiB/GPU cap
print("Mean routed bpw:", (u + d).mean() / 2.0)
print("Per-layer mean bpw (first 5, last 5):", (u + d).mean(1)[:5]/2, (u + d).mean(1)[-5:]/2)
```

### Compare per-expert BF16 errors against your own ranking metric (e.g. `P_e` output energy)
```python
import json
from pathlib import Path
records = [json.loads(p.read_text()) for p in sorted(Path("data/pilot-192/experts").glob("l*.json"))]
late = [r for r in records if r["layer"] in (35, 40, 60)]
# Each record has r["scores"]["u2d2"], ["u3d3"], ["u4d4"], ["u2d3"], ["u3d2"], etc.
```

---

## 4. Highest-Value RunPod Experiments (What Our Local 4090 Cannot Easily Do)

Our local desktop is a single 24 GB RTX 4090 + 47 GiB RAM, so all full-model KL checks so far used the shipped `3.25bpw` checkpoint as reference and spliced 1–3 layers at a time. On RunPod (multi-GPU / high-VRAM BF16 host), the highest-leverage validations are:

1. **True BF16 teacher KL (`KL(BF16 || quant)`) on full-model schedules:**
   - Compare **`HBP 3.25bpw` (6-bit dense)** vs **`HBP 3.08bpw-v2`** vs **`2.90bpw` adaptive (`data/ep4-replay/2.9.npz`)** vs **`2.75bpw` adaptive (`data/ep4-replay/2.75.npz`)** on matched engineering + long tool-call traces.
   - Report **assistant KL**, **tool-span KL**, and **schema/tool-call exact validity** separately.
2. **Ranking signal bake-off (`P_e` output energy vs `gate²` share vs hybrid):**
   - HawkBearPig's `3.08bpw-v2` (`4e6532c0`) ranked experts by gate-weighted **output energy** `P_e = sum_t g_{t,e}^2 * ||y_{t,e}||^2` (plus per-expert error), whereas our v2 routing pass only saved scalar gate sums (`mass`, `tool_mass`).
   - Test on real BF16 layers (`L16–47` and `L48–63`) whether `P_e × Δerr` beats `gate_mass × Δerr` on equal-byte `3/3 -> 2/2 + 4/4` bit swaps, and check whether tool-call protection still needs an explicit `tool_mass` floor so low-energy tool delimiters don't get demoted!
3. **Contiguous early-layer compression drift (`L1–L15` at ~128–160 cold-tail experts/layer):**
   - Our `early-splice` proved 48 experts in `L1, L3, L4` are benign, and `cross-forward` (`data/cross-forward/`) showed that pushing L1 all the way to `240/256` experts crosses into L1's hot body (`L1 ΔSSE` jumps `6.7×`, `L2` routing overlap drops `0.9955 -> 0.9855`, long-context tool disagreement rises `+0.155%`), whereas `middle` (`160` L1 / `52` L40) won on NLL & accuracy and `less_early` (`80` L1 / `72` L40) minimized KL vs HBP 3.25.
   - Full-BF16 RunPod testing can check `KL(BF16 || arm)` directly (removing the 3.25 reference bias!) and verify whether compressing **~128–160 experts/layer across all 15 early layers (`L1–15`) simultaneously** stays flat or accumulates drift into `L16–47`.
4. **Asymmetric `3/2` vs `2/3` in late layers + 2-bucket vs 3-bucket per layer:**
   - Our 192-expert pilot found **`2/3` beats `3/2` on 80/80 early experts (L1–7) and 30/32 mid-early (L16–19)**, while **`3/2` beats `2/3` on 65/80 late experts (L35–63, including 16/16 in L40)** — closely matching `3.08bpw-v2`'s `down` promotions in `L16–31` and `up` promotions in `L32–47`.
   - Test whether constraining each layer to **2 distinct `(u, d)` buckets** (simpler fused kernel dispatch) loses negligible KL vs allowing **3 buckets (`2/2`, `3/3`, `4/4`)** in `L32–63`.
5. **Dense 6-bit vs 5-bit + `lm_head` 6-bit vs 8-bit on long tool-call traces:**
   - Verify our `0.000230` vs `0.000087` nats/GiB ROI estimate directly on tool-call validity and check whether keeping `lm_head` at 8-bit (~0.3 GiB extra) meaningfully helps strict JSON/tool-argument accuracy.

---

## 5. What Is *Not* Claimed Here

- Local expert-output RMS reductions (`-41.5%` tool SSE on 48 late experts) do **not** automatically guarantee proportional end-to-end KL drops until validated by full-model BF16 teacher KL.
- CPU/GPU microsecond stall estimates in `data/check-290/` and `data/ep4-replay/` are route-replayed simulations, **not** physical Blackwell/EPYC server benchmarks.
- `early-splice` and `cross-forward` measure KL against the shipped `Ergo-EXL3-3.25bpw` checkpoint (not a BF16 teacher), so small KL differences (`~0.0002` nats) can partially reflect divergence from 3.25's quantization noise; ground-truth NLL/accuracy and RunPod BF16 teacher KL are complementary checks.
