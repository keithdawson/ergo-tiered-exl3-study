# Ergo Tiered EXL3 Study — Findings, Design Rationale & Data Handoff

> **TL;DR for HawkBearPig & RunPod testing:** This repo bundles all of our public-safe aggregate data (~16 MB), charts, `(63, 256)` candidate bit-width schedules, 192 real BF16 expert quantization measurements, full-model splice KL checks, and EP4/CPU placement simulations behind our **~2.90 bpw tiered EXL3 Ergo** design — plus a [machine-readable data guide](AGENT_DATA_GUIDE.md) for your RunPod agent.
>
> **Big picture:** Independent of your `Ergo-EXL3-3.08bpw-v2` release, our measurements converged on remarkably similar physics — early layers (`L1–15`) are extraordinarily forgiving, mid/late layers (`L16–63`) carry the sensitivity, `down` matters more than `up` early while `up` flips ahead of `down` in late layers (`65/80` experts in `L35–63`, `16/16` in `L40`), and trading cold experts down to 2-bit to fund hot/sensitive 4-bit experts in late layers cuts measured BF16 tool-call squared error by **41.5% at identical bytes**.

---

## 1. What We Are Building For (Hardware & Constraints)

Everything below is shaped by one concrete production target (**Pandora**):
- **GPUs:** 4× RTX PRO 6000 Blackwell (SM120, **96 GiB GDDR7 each = 384 GiB VRAM**, ~1.5–1.8 TB/s/GPU) running **EP4** (expert-parallel 4-way).
- **Host CPUs:** Dual EPYC 9655 (**~900–1,000 GB/s aggregate DDR5**, ~2.15 TB RAM) running a **parallel CPU MoE sidecar** for cold/evicted experts.
- **Workload:** Engineering, reverse engineering (Ghidra/disassembly), HDL/embedded/CUDA, and long agentic tool-calling sessions. **1–2 concurrent users ~99% of the time**, occasional burst up to **C=8** (explicitly capping optimization at C=8 so we don't sacrifice single-user accuracy for a 0.1% concurrency tail).
- **KV & Speculation:** FP8 E4M3 KV cache (~8 KiB/token/GPU) + BF16 `Ergo-dspark` draft model with dynamic draft-width scaling under load.
- **VRAM math:** Leaving ~15–18 GiB/GPU for 6-bit dense weights (`3.63 GiB/GPU`), metadata, KV cache, draft model, and CUDA workspaces gives **~76–80 GiB/GPU (~304–320 GiB total)** for GPU-resident routed experts, with the remaining cold/overflow routed experts served in parallel by the ~1 TB/s CPU sidecar.

---

## 2. Why We Made Each Choice (and How the Data Pointed There)

### Choice 1: Keep Attention, Shared Experts & Output Head at **6-bit EXL3** (not 5-bit, not BF16)

Using your published `3.25bpw` / `3.23bpw` / `3.08bpw` results, the KL-per-GiB ROI has a sharp knee right at 6-bit dense ([full breakdown](docs/DENSE_6BIT_VS_5BIT_ROI.md)):

| Change | Size Saved (Total / per GPU) | Approx. ΔKL | KL Cost / GiB Saved | Verdict |
|---|---:|---:|---:|---|
| **Dense + head: BF16 → 6-bit** | **24.22 GiB** (`6.06 GiB/GPU`) | ~0.0021 nats | **0.000087 nats/GiB** | **Clear win** (+ ~2.6× faster C=1 reads) |
| **Routed experts: 3.23 → 3.08 bpw** | ~18.9 GiB (`4.7 GiB/GPU`) | ~0.0023 nats | **0.000120 nats/GiB** | Good middle ground |
| **Dense + head: 6-bit → 5-bit** | **2.17 GiB** (`0.54 GiB/GPU`) | ~0.0005 nats | **0.000230 nats/GiB** | **Bad trade** (~2× worse KL/GiB, hits 100% of tokens) |

Going from 6-bit to 5-bit dense only recovers ~0.54 GiB/GPU (~30 routed experts/GPU) while paying ~2× worse KL/GiB on the exact dense path every tool-call delimiter traverses and requiring an extra `K=5` dense kernel. Keeping 6-bit dense (based on your `3.25bpw` dense weights) and spending our compression budget selectively on routed experts is strictly better.

---

### Choice 2: Domain-Contrast Routing Calibration (5.5M Tokens, 90 Domains)

We ran the unchanged `Ergo-EXL3-3.25bpw` (`7bdc9cac`) router over **5.5M tokens** (2,966 rows up to 8,178 tokens, 38 keep/protected engineering + tool-use + 8 protected-language domains vs 52 contrast domains; separate 877,611-token `eval` split stays untouched).

![Routing exposure across 90 domains on 5.5M tokens](charts/v2-exposure.png)

| Experts selected / layer | Uniform random | Keep domains | Tool spans | Contrast domains | Highest keep domain |
|---:|---:|---:|---:|---:|---|
| 32 | 12.50% | 3.61% | 5.52% | 11.76% | `agentic_tool_use` 5.93% |
| **64** | **25.00%** | **10.22%** | **14.36%** | **24.26%** | `agentic_tool_use` 15.26% |
| 96 | 37.50% | 18.94% | 24.94% | 37.28% | `agentic_tool_use` 26.81% |
| 128 | 50.00% | 29.14% | 37.29% | 50.21% | `agentic_tool_use` 39.83% |

**What this showed:**
1. Ergo has **real domain specialization** (347 strongly contrast-specialized experts), so demoting cold/contrast experts captures <½ as much keep-domain traffic as random selection.
2. **Tool calls are more diffuse than average keep domains** (`14.36%` vs `10.22%` at 64/layer, jumping to `24.94%` at 96/layer), so tool-call mass *must* be explicitly weighted in the ranking score — otherwise blind domain demotion clips tool syntax first.

---

### Choice 3: Weight by **KL Sensitivity × Traffic** (Why Naive `score / bytes_saved` Fails)

Our first instinct was to rank experts globally by `routing_score / bytes_saved`. Running the numbers against your `3.25bpw` layer weights (`lw`) and survey RMS anchors exposed a nasty trap ([reproduce with `scripts/kl_budget_check.py`](scripts/kl_budget_check.py)):

- Going to `(2, 2)` in **L60** (`4/4 → 2/2`, saves 4 units) inflicts **26.6× more KL-weighted error per byte saved** than in **L1** (`2/3 → 2/2`, saves 1 unit), and **32.1× more in L40**.
- Because L60 saves 4× as many bytes per expert as L1, a naive `routing_score / bytes_saved` rule **inverted KL priority** — gutting 111–115 experts in L60 while barely touching L1–15 (`23/layer`)!
- Switching to `lw × Δerror × traffic / bytes_saved` at the **exact same 37.75 GiB saved** cut modeled added keep noise by **>55%** (`1.479× → 1.178× HBP`) and tool noise by **~70%** (`1.653× → 1.192× HBP`), shifting demotions from L60 (`111 → 16`) into L1–15 (`23 → 221/layer`).

---

### Choice 4: Real BF16 192-Expert Pilot — Depth Reversal (`2/3` vs `3/2`) & Benign Early `down-2`

To replace proxy assumptions with real weights, we fetched **192 real BF16 experts** (`25.78 GB`, 16/layer across 12 layers: `L1, 3, 4, 5, 7, 16, 19, 35, 39, 40, 60, 63`), re-encoded every `(u, d)` bit pair with `exllamav3 @ b1adc573` (`mul1`) on `fit` hidden states, and measured gate-weighted RMS against true BF16 outputs on independent `dev` engineering/tool sessions ([all 192 JSONs in `data/pilot-192/`](data/pilot-192/)).

![192-expert BF16 pilot depth reversal and EP4 CPU stall](charts/ergo-pilot.png)

**Three major findings from real BF16 weights:**
1. **Clean up/down reversal with depth at 5 total bits:**
   - **L1–L7:** `2/3` beats `3/2` on **80 / 80** experts (100%!).
   - **L16–L19:** `2/3` still beats `3/2` on **30 / 32** experts (94%).
   - **L35–L63:** The preference flips — **`3/2` beats `2/3` on 65 / 80 experts (81%)**, including **`16/16` in L40** and **`56/64` across L35/39/40/60**!
   - *Remarkable convergence with your `3.08bpw-v2` (`4e6532c0`):* You independently found **0 worthwhile promotions in L1–10**, concentrated `down` promotions in `L16–31`, and concentrated `up` promotions in `L32–47`! ([Detailed comparison](docs/HBP_V2_PER_EXPERT_NOTE.md))
2. **Early `down-2` is benign in a full 64-layer forward pass (`data/early-splice/`):**
   - Splicing 48 real re-encoded BF16 `down` matrices across `L1, L3, L4` into the full 64-layer forward (`48,748` assistant tokens, `16,044` tool tokens, exact `0.0` repeat drift):
   - `candidate_d2` vs `control_d3`: assistant KL **`0.003530` vs `0.003582`** (`Δ = -0.000053`, 95% CI `[-0.000498, +0.000362]`), tool KL **`0.002826` vs `0.002581`** (`Δ = +0.000245`, CI spans zero), tool accuracy **`90.56%` vs `90.49%`**.
3. **Whole-layer equal-byte cross-layer A/B (`data/cross-forward/` — L1 vs L40, `1,472 MiB` saved in every arm):**
   - We spliced full-layer real BF16 re-encodes (`L1: 2/3 → 2/2`, `L40: 4/4 → 2/2`) across three equal-byte trade-offs on 38 engineering/tool sessions (`48,748` assistant / `16,044` tool tokens):

   | Arm (`1,472 MiB` saved) | L1 → `2/2` | L40 → `2/2` | L1 ΔSSE | L40 ΔSSE | Asst KL ↓ | Asst NLL ↓ | Asst Acc ↑ | Tool KL ↓ | Tool Acc ↑ | L2 Overlap |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | `baseline` (HBP 3.25) | 0 | 0 | 0 | 0 | 0.000000 | 0.64213 | 82.25% | 0.000000 | 90.51% | 1.0000 |
   | `less_early` | 80 | 72 | 205.0 | 910.8 | **0.003529** | 0.64274 | 82.23% | **0.002395** | 90.56% | 0.9955 |
   | `middle` | 160 | 52 | 697.1 | 662.7 | 0.003724 | **0.64187** | **82.30%** | 0.003149 | **90.58%** | 0.9911 |
   | `more_early` | 240 | 32 | 1379.1 | 419.4 | 0.003738 | 0.64204 | 82.26% | 0.002678 | 90.56% | 0.9855 |

   - **Crucial real-world correction to the static proxy:** All three arms had tiny KL (`0.0035–0.0037` nats) and zero accuracy loss (`middle` actually posted the lowest NLL and highest assistant accuracy `+0.074%` vs `less_early`, 95% CI `[+0.010%, +0.139%]`). **However, pushing L1 all the way to 240/256 experts (`more_early`) did *not* beat `less_early` on KL** and raised long-context (`4097–8192`) tool disagreement (`0.453%` vs `0.298%`, `+0.155%`, 95% CI `[+0.016%, +0.372%]`). Why? Crossing `160 → 240` in L1 leaves the cold tail and hits L1's **hot body** (`L1 ΔSSE` jumps `6.7×`, dropping immediate `L2` routing overlap from `0.9955 → 0.9855` across all 62 remaining layers), while `32 → 72` cold contrast experts in L40 still sit deep in the cold tail. **Takeaway:** Cap early-layer demotions around **~128–160 experts** (protecting L1–15's hot body) while also taking the cold contrast tail (~48–64 experts) in mid/late layers!

---

### Choice 5: Equal-Byte Bit-Swapping (`3/3 → 2/2 + 4/4`) Works on Real BF16 Weights

Can we *sacrifice* cold experts to 2-bit specifically to **fund 4-bit promotions** on hot/sensitive late-layer experts at the exact same storage budget? We tested all 48 measured BF16 experts in `L35, L40, L60`, holding total packed storage fixed at **`1,112 MiB` (`2.896 bpw`)** ([data in `data/check-290/pilot.csv`](data/check-290/pilot.csv)):

![Trading bits at fixed storage and CPU exception stall](charts/check-290-trade.png)

| Swaps (`2×3/3 → 2/2 + 4/4`) | 2-bit | 3-bit | 4-bit | Overall Dev RMS ↓ | Tool-Call RMS ↓ | Tool Squared Error vs 0 swaps |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 43 | 0 | 8.62% | 8.27% | baseline |
| 4 | 9 | 35 | 4 | 7.94% | 6.92% | −30.0% |
| **6** | **11** | **31** | **6** | **7.86%** | **6.32%** | **−41.5%** (−16.8% dev SSE) |
| 8 | 13 | 27 | 8 | 7.88% | 6.33% | −41.4% |
| 14 | 19 | 15 | 14 | 8.63% | 6.80% | −32.4% (over-swapped) |
| 21 | 26 | 1 | 21 | 8.62% | 6.95% | −29.4% |

There is a crisp **U-shaped sweet spot**: trading ~10–15% of experts down to 2-bit to promote sensitive late-layer experts to 4-bit cuts measured local tool-call squared error by **41.5%** at identical bytes, while pushing too far starts hurting overall error again.

---

### Choice 6: Target **~2.90 bpw** Routed + Support **K=4 on GPU** + Smart EP4/CPU Placement

Why `~2.90 bpw` (~365.4 GiB routed trellises, ~418 GB checkpoint; `2.82` / `2.75` fallbacks in [`data/ep4-replay/`](data/ep4-replay/)) and why invest in a **`K=4` GPU kernel** rather than banishing 4-bit experts to CPU?

1. **4-bit on CPU only scales to ~32 rare exceptions, not thousands:**
   - A `4/4` expert is `32 MiB` (2× a `2/2` expert: ~37.3 µs CPU read vs ~22.4 µs GPU read).
   - Replaying recorded routes on Layer 40 (`C=1, T=9`, 78 GiB/GPU): 32 dispatch-limited CPU exceptions read `49 MiB` CPU vs `269 MiB` busiest GPU (hidden completely behind GPU!). Forcing *all* `4/4`s onto CPU flips that to `1,134 MiB` CPU vs `16 MiB` GPU — bottlenecking every single draw.
   - Across late layers `32–63`, 32 dispatch-limited exceptions add essentially zero exposed stall (`0.90 / 0.41 / 0.91 µs` at 1 / 2 / 8 sessions), whereas unrestricted exceptions spike to `13.00 µs` at `C=8`.
   - Meanwhile, our adaptive `2.90 bpw` allocator wants **~1,568–3,984** full `4/4` experts concentrated in sensitive layers ([`data/check-290/schedules.json`](data/check-290/schedules.json)). Therefore **`K=2, 3, 4` on GPU** unlocks the full accuracy gain, while **Elastic VMM shifting** (already supported in Hyperflare's `ElasticGoodputController`!) can keep extra `4/4` experts on GPU at `C=1–2` and gracefully shift cold ones to CPU when `C=8` KV pressure rises.
2. **Layer-balanced (minimax) eviction eliminates late-layer token cliffs:**
   - Global hits-per-byte eviction piles evictions onto expensive layers, causing `64.6 µs` (`76 GiB/GPU`) to `174.7 µs` (`72 GiB/GPU`) CPU stalls at `C=8, T=9`.
   - Minimax per-layer balancing cuts that to **`4.8 µs`** at `76 GiB/GPU` and **`60.4 µs`** at `72 GiB/GPU` (right panel of `charts/ergo-pilot.png`).
3. **Co-activation anti-affinity EP4 permutation is a free `~7%` single-user speedup:**
   - Permuting expert IDs across the 4 EP ranks at pack time (bit-exact, zero VRAM/accuracy cost!) to push frequently co-activated experts onto *different* GPUs cuts same-rank collisions (`24.8% → 21.9%`) and drops the busiest GPU's active experts at `C=1, T=1` from **`3.53 → 3.28` (`−7.1%`)**.

---

## 3. Where Your RunPod Rig Can Uniquely Push This Forward

Our local test box is a single 24 GB RTX 4090 + 47 GiB RAM, so we could only splice 1–3 layers into `3.25bpw` at a time and couldn't run a full BF16 teacher forward pass. On RunPod, **five high-leverage experiments** would immediately lock down the final build:

1. **Full-model BF16 teacher KL (`KL(BF16 || quant)`) head-to-head:**
   - Compare `3.25bpw` (6-bit dense) vs `3.08bpw-v2` vs our `2.90bpw` (`data/ep4-replay/2.9.npz`) vs `2.75bpw` (`2.75.npz`) on matched engineering + long tool-call traces, reporting assistant KL, tool-span KL, and tool-call schema validity separately.
2. **Your `P_e` output-energy ranking vs our `gate²` share ranking (and hybrid):**
   - Your `3.08bpw-v2` insight — weighting experts by gate-weighted **output energy** `P_e = Σ g² ||y||²` instead of scalar routing mass — is super compelling. Testing `P_e × Δerr` vs `gate_mass × Δerr` (and checking whether tool tokens still need an explicit `tool_mass` floor so low-norm JSON/tool delimiters aren't under-protected!) on real BF16 layers would be huge.
3. **Contiguous `L1–L15` compression drift test:**
   - Confirm whether compressing all 15 early layers (`L1–15`) together to `2/2` / `2/3` stays as benign as our 3-layer (`L1, L3, L4`) splice or induces cumulative drift into `L16–47`.
4. **2-bucket vs 3-bucket per layer in `L32–63`:**
   - Check how much BF16 KL (if any) is lost by restricting each layer to 2 distinct `(u, d)` widths (simpler fused MoE kernel dispatch) vs allowing 3 widths (`2/2`, `3/3`, `4/4`) in the hottest late layers.
5. **Dense 6-bit vs 5-bit & `lm_head` 6-bit vs 8-bit on strict tool calling:**
   - Confirm our `0.000230` vs `0.000087` nats/GiB ROI directly on end-to-end tool-call accuracy, and check whether 8-bit `lm_head` (+0.3 GiB) is worth it.

---

## 4. Related Repos, Tools & Reproduction

- **Companion calibration & routing repo:** [`keithdawson/ergo-calibration`](https://github.com/keithdawson/ergo-calibration) — full 5.5M-token routing study, corpus recipes ([`RECIPES.md`](https://github.com/keithdawson/ergo-calibration/blob/main/RECIPES.md)), layer-streaming router pass, and unit tests.
- **Runtime / Hyperflare integration branches:** [`hyperflare-inference@ergo-tiered-exl3`](https://github.com/keithdawson/hyperflare-inference/tree/ergo-tiered-exl3) · [`hyperflare-recipes@ergo-tiered-exl3`](https://github.com/keithdawson/hyperflare-recipes/tree/ergo-tiered-exl3) *(tracks mixed-width EXL3 / EP4+CPU integration separately)*.
- **All 23 research, BF16-fetch, quantization, placement & plotting tools:** [`tools/`](tools/README.md) (including `fetch_ergo_bf16_experts.py` for HTTP range-request single-expert BF16 downloads, `pilot_codec.py`, `splice_probe.py`, `cross_forward.py`, `plan_tiered_exl3.py`, `check_290.py`, `ep4_replay.py`, and chart generators).
- **[`AGENT_DATA_GUIDE.md`](AGENT_DATA_GUIDE.md)** — Complete file schemas, caveats, and Python loading snippets for your RunPod agent.
- **Detailed technical notes:** [`ERGO_290_DECISION.md`](docs/ERGO_290_DECISION.md) · [`ERGO_OVERNIGHT_RESULTS.md`](docs/ERGO_OVERNIGHT_RESULTS.md) · [`HBP_V2_PER_EXPERT_NOTE.md`](docs/HBP_V2_PER_EXPERT_NOTE.md) · [`DENSE_6BIT_VS_5BIT_ROI.md`](docs/DENSE_6BIT_VS_5BIT_ROI.md) · [`ROUTING_METHODS.md`](docs/ROUTING_METHODS.md)
- **Raw aggregate data:** [`data/routing/v2/`](data/routing/v2/) · [`data/pilot-192/`](data/pilot-192/) · [`data/early-splice/`](data/early-splice/) · [`data/cross-forward/`](data/cross-forward/) · [`data/check-290/`](data/check-290/) · [`data/ep4-replay/`](data/ep4-replay/)
- **Reproduce everything on CPU (Python 3.11 + NumPy):**
  ```bash
  python scripts/analyze_routes.py
  python scripts/kl_budget_check.py
  python scripts/inspect_study.py
  ```
