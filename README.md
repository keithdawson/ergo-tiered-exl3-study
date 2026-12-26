# Ergo Tiered EXL3 Study — Findings, Design Rationale & Data Handoff

> **WAVE 7 FINAL RELEASE & LIVE INTERACTIVE ATLAS (Dec 24, 2026):**
> - **Live Atlas (GitHub Pages):** <https://keithdawson.github.io/ergo-tiered-exl3-study/> *(90 domains, 16,128 experts, Wave 7 error maps & leaderboards — zero backend, runs offline)*
> - **Full Wave 7 Report:** [`docs/WAVE7_RESULTS.md`](docs/WAVE7_RESULTS.md) · **Single-GPU / Low-Budget Playbook:** [`docs/SINGLE_GPU_PLAYBOOK.md`](docs/SINGLE_GPU_PLAYBOOK.md) · **Code & CPTC CUDA Kernels:** [`wave7/`](wave7/README.md) · **Aggregates:** [`data/wave7/`](data/wave7/)
> - **Follow-On Study (`NemoChonk-Nano-95B`):** [`keithdawson/nemochonk-nano-exl3-study`](https://github.com/keithdawson/nemochonk-nano-exl3-study) · **Live Nano Atlas:** <https://keithdawson.github.io/nemochonk-nano-exl3-study/>
> - **Hugging Face Weights (weights only, no serving cores):**
>   - **Arm A (`mul1`, `3.08bpw` class):** <https://huggingface.co/keithdawson/Ergo-EXL3-3.08bpw-Agentic>
>   - **Arm B (`cptc-e2m5-q6-l16`, `3.08bpw` class):** <https://huggingface.co/keithdawson/Ergo-EXL3-CPTC-E2M5-3.08bpw-Agentic>
> - **Headline `v3/dev` (non-sealed dev, 89 families / 66.3k asst tok vs BF16 teacher):** **Arm A** `0.010709` KL (`−7.64%` vs **Hawk-Match / Arm C** `0.011595`, edging `Hawk 3.08v2` `0.010867` despite a `+6.71%` pipeline gap on identical widths); **Arm B (`CPTC-E2M5`)** **#1 English** (`0.007514` / `0.021340` / `0.584974` NLL), **#1 overall disagreement** (`0.025458`), **#1 reasoning** (`0.006882` / `0.025151`), at a `+10.58%` multilingual KL cost. Sealed eval sets remain untouched.
>
> ![Ergo 1.1T Wave 7 v3/dev Quality vs. Exact BF16 Teacher](charts/wave7-leaderboard.png)

> **Historical Synthesis (Dec 15 — Zero Proxy Leaderboards):**
> - **[`docs/CLAUDE_BUY_SELL_MARGIN_MAP.md`](docs/CLAUDE_BUY_SELL_MARGIN_MAP.md)** · **[`charts/buy-sell-margin-map.png`](charts/buy-sell-margin-map.png)** · **[`data/buy-sell-map/`](data/buy-sell-map/)** · **[`data/hbp-308v2-bf16-eval/`](data/hbp-308v2-bf16-eval/)**
> - Direct empirical per-4 MiB-bit buy/sell prices across all **364 BF16-measured experts (28 layers)** + **full streamed BF16 ground-truth eval of `HawkBearPig/Ergo-EXL3-3.08bpw-v2`** vs `3.25` + a tight **3-test propagation-aware RunPod validation ladder** (`Test 1` splices on `3.08 v2` with seed control → `Test 2` sequential early-sell budget from `L1` gated at `L32` → `Test 3` byte-neutral `3.08-BS` full calibrated build).
> - **Key headline findings:**
>   1. **Exact `3.08 v2` vs `3.25` vs BF16:** `3.08 v2` beats `3.25` by **`−8.1%*`** on robust Asst KL and leads on **all-token router overlap vs BF16 at 28 of 29 layers** (`+0.8 pp`, built in `L1–7` where widths match → sequential pipeline win). Its apparent `4K–8K` tool gap was a single session (`dask pr_8501`, `144%` of delta — without it `3.08 v2` beats `3.25` at `0.91×`!).
>   2. **Orientation flip (`ρ = +0.86` with Hawk's `depth.csv`; additivity `×0.985`):** `up` costs **`×0.12`** of `down` in `L1–15`, `×0.60` in `L16–31`, and flips to **`×1.52–1.94`** in `L32–63`.
>   3. **Untouched cheap sells in `3.08 v2`:** **3.75 GiB** splice-tested cold-96 `down 3→2` in `L1–8, 13, 14` (`≈0` KL on fixed background; router perturbation *shrinks* with depth) + **4.50 GiB** local-only cold-128 `up 3→2` in `L9–12, 15–18, 20` (untested end-to-end).
>   4. **Highest-ROI local buys:** **`up 3→4` in `L42–62`** (`13.7 GiB` left at `up=3` in `L48–62`; local + Hawk's survey agree, untested end-to-end).
>   5. **Per-expert targeting:** Traffic-weighted cost variance splits **44% layer × orientation, 37% traffic (use corpus union — our top-32 overlaps Hawk's by only `0.29–0.37`), 19% per-expert difficulty**; **Hawk's own down-proxy (`quantization_report.json`) predicts our BF16 difficulty at `ρ = +0.42 [+0.26, +0.57]`**.
>   6. **Closure on `L40 e155` (the outlier expert Hawk flagged in `l40_tool_choice.json`):** Locally it jumped `+45.74` dev tool SSE because it ranked `246/256` (cold) in our `fit` corpus yet `9/256` (`1,107` tokens) on our `dev` panel. End-to-end against the exact BF16 teacher (`Stage 1B` Hawk `C` vs `B`), keeping `L40 e155` at `4/4` was **completely flat** (`Asst +0.000016` CI `[−0.000070, +0.000136]`, `tool/513–8192 +0.000021` CI `[−0.000075, +0.000104]`), and on our fresh 662k-token external tool sweep (`Stage 4`, 4 ungated agentic/SWE datasets up to 16K) it ranked **186th–250th / 256** across all 7 tool/coding sub-slices — confirming it was a dev-panel corpus quirk rather than a universal tool-call backbone, and reinforcing why traffic ranking should use a corpus union.
> - **Standalone RunPod-Ready Size Allocator ([`tools/allocate_ergo.py`](tools/allocate_ergo.py)):** Zero private paths, NumPy-only CLI that picks any target size (`--target-gib` or `--target-bpw`), runs in `--mode pure-vram` or `--mode hybrid-ep4 --gpu-cap-gib 67..76`, supports multi-tier domain shedding (`--tier-preset tiered-work|agentic-heavy|keep-raw` or custom `--domain-weights` so contrast & foreign languages shed before SWE/systems/agentic), and accepts drop-in RunPod empirical overrides (`--layer-weights`, `--move-prices`, `--extra-traffic`, `--down-proxy`, `--envelope`; run `python tools/allocate_ergo.py --dump-templates templates/` for schemas):
>   ```bash
>   # Byte-neutral 3.08-BS swap vs 3.08 v2 (spliced early sells -> late up buys, 3-pair/layer):
>   python tools/allocate_ergo.py --base 3.08v2 --target-gib 385.0 --envelope strict-308 --early-down-cap 96 --early-up-cap 0 --out out/308_bs
>   # Pure-VRAM 2.90 bpw avoiding all late 3->2 cuts (plug in RunPod overrides as they arrive):
>   python tools/allocate_ergo.py --base 3.08v2 --target-bpw 2.90 --envelope empirical --early-down-cap 128 --early-up-cap 256 --out out/290_vram
>   # Hybrid 4x96 GiB EP4+CPU at 67 GiB/GPU (2M KV floor) with zero-VRAM CPU late recovery:
>   python tools/allocate_ergo.py --base 3.08v2 --target-gib 375.0 --mode hybrid-ep4 --gpu-cap-gib 67.0 --restore-cpu-to-base --out out/ep4_67g
>   ```
>
> ![Empirical Buy/Sell Margin Map & Published 3.08 v2 Router Fidelity](charts/buy-sell-margin-map.png)

> **Background & Historical Context:** This repo bundles all of our public-safe aggregate data, charts, `(63, 256)` candidate bit-width schedules, 364 real BF16 expert quantization measurements, full-model splice KL checks, and EP4/CPU placement simulations — plus a [machine-readable data guide](AGENT_DATA_GUIDE.md) for your RunPod agent. *(Note: our 1–2 layer tests calibrated both `up` and `down` on frozen inputs; no full 63-layer sequential calibration has been run yet on our schedules — that is Test 2 & Test 3 in the RunPod ladder above.)*

---

## 1. What We Are Building For (Hardware & Constraints)

Everything below is shaped by one concrete production target (**4x96 GiB EP4+CPU**):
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

![Domain specialization by layer depth and expert breadth across 90 domains](charts/discord-domain-routing.png)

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

![Ergo EXL3 quantization physics: 2/3 vs 3/2 depth reversal and equal-byte bit swaps](charts/discord-quant-physics.png)

**Three major findings from real BF16 weights:**
1. **Clean up/down reversal with depth at 5 total bits:**
   - **L1–L7:** `2/3` beats `3/2` on **80 / 80** experts (100%!).
   - **L16–L19:** `2/3` still beats `3/2` on **30 / 32** experts (94%).
   - **L35–L63:** The preference flips — **`3/2` beats `2/3` on 65 / 80 experts (81%)**, including **`16/16` in L40** and **`56/64` across L35/39/40/60**!
   - *Remarkable convergence with your `3.08bpw-v2` (`4e6532c0`):* You independently found **0 worthwhile promotions in L1–10**, concentrated `down` promotions in `L16–31`, and concentrated `up` promotions in `L32–47`! ([Detailed comparison](docs/HBP_V2_PER_EXPERT_NOTE.md))

   **Putting every layer and orientation on one common currency — Marginal Error Reduced per `4 MiB` Bit (`lw × ΔRMS² / Δbits`, ×10⁻³, higher = more worth buying):**

   | Layer (`lw`) | `2/2 → 2/3` (`+1` down) | `2/3 → 3/3` (`+1` up) | `2/2 → 3/2` (`+1` up) | `3/2 → 3/3` (`+1` down) | `3/3 → 4/4` *(per 4 MiB bit)* |
   |---|---:|---:|---:|---:|---:|
   | **L1** (`0.33`) | **0.99** | 0.03 | 0.01 | 1.01 | — |
   | **L5** (`0.33`) | **0.45** | 0.12 | 0.11 | 0.46 | — |
   | **L7** (`0.33`) | **1.16** | 0.40 | 0.41 | 1.15 | — |
   | **L16** (`0.46`) | **3.30** | 1.11 | 1.26 | 3.16 | — |
   | **L19** (`0.50`) | **4.45** | 2.00 | 1.89 | 4.56 | — |
   | **L35** (`1.48`) | 16.92 | 19.91 | **20.73** | 16.10 | **4.75** |
   | **L40** (`1.81`) | 10.14 | 21.64 | **20.79** | 10.99 | **4.07** |
   | **L60** (`1.23`) | 9.43 | 15.18 | **12.71** | 11.91 | **3.09** |

   Multiplying each transition by an expert’s work/tool `traffic(l, e)` lets a single DP optimizer separate everything automatically: never waste an `up` bit in `L1–7` (`0.03–0.40`), keep hot early experts at `2/3`, let cold tails drop to `2/2`, and spend bits on `3/3` / `4/4` (or `4/3`) in `L35–63` (where even `3/3 → 4/4` buys ~4× more per bit than `2/2 → 2/3` in `L1–7`!). Reproduce directly via `python scripts/inspect_study.py`.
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

   - *Takeaway:* Pushing L1 past 160 to `240/256` hits L1's hot body (`6.7×` local ΔSSE jump, `L2` overlap `0.9955 → 0.9855`, higher `4K–8K` tool disagreement `+0.155%`), motivating our clean same-width union follow-up below.

4. **Paired L10 + L40 224-Expert Same-Width Union A/B — Pristine-Hessian `v2` (`data/l10-l40-union/`, `1,536 MiB` saved/arm):**
   - To eliminate calibration/re-encoding drift (`KL(shipped || fresh_native) = 0.003164`), we re-encoded the **exact same 224-expert union** (`160` L10 `3/3` + `64` L40 `4/4`) as `fresh_native`, then substituted pristine-Hessian `2/2` experts (`H.clone()`, verified bit-identical width-order invariance `4→2 == 2→4`, `exact 0.000000 repeat drift`) across three equal-byte (`1,536 MiB`) arms:

   ![Experiment 3 v2 clean L10 + L40 union A/B](charts/exp3-l10-l40-union.png)

   | Arm (`1,536 MiB` saved) | L10 `2/2` | L40 `2/2` | Clean Local ΔSSE | Asst `KL_fresh` ↓ | Tool `KL_fresh` ↓ | Non-Tool `KL_fresh` ↓ | `4K–8K` Asst `KL_fresh` ↓ | Asst NLL ↓ | Asst Acc ↑ | Tool Acc ↑ | L11 Flips ↓ |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | `fresh_native` (control) | 0 | 0 | `0` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.64225` | `82.26%` | `90.51%` | `0.00%` |
   | **`balanced` (8.4% / 6.5%) ★** | 64 | 64 | `975` | **`0.002665`** | **`0.001767`** | **`0.003105`** | **`0.000869`** | **`0.64175`** | **`82.29%`** | **`90.56%`** | **`0.50%`** |
   | `fixed_128` (24.9% / 2.3%) | 128 | 32 | **`914`** | `0.003099` | `0.002364` | `0.003460` | `0.001070` | `0.64236` | `82.20%` | `90.46%` | `0.98%` |
   | `aggressive` (35.3% / 0.8%) | 160 | 16 | `1,159` | `0.003075` | `0.002017` | `0.003593` | `0.001047` | `0.64206` | `82.26%` | `90.55%` | `1.28%` |

   - **Decisive verdict — Balanced low-exposure cold tails beat aggressive early dumping across EVERY metric:**
     - `balanced` (`64` L10 / `64` L40) **statistically beat BOTH `fixed_128` and `aggressive`** on Assistant `KL_fresh` (`+0.000435` CI `[+0.000159, +0.000938]`; `+0.000410` CI `[+0.000208, +0.000691]`), Tool `KL_fresh` (`fixed − bal = +0.000598`, CI `[+0.000013, +0.002200]`), Non-Tool `KL_fresh`, and `4K–8K` long-context `KL_fresh` (`+0.000200` / `+0.000178`), while posting the **best NLL (`0.64175`) and highest accuracy (`82.29%` / `90.56%`)**!
     - **Why (downstream routing cascade > raw local SSE):** Even though `fixed_128` had slightly lower summed *local* BF16 ΔSSE (`914` vs `975`), demoting `64 → 128` experts in L10 (`8.4% → 24.9%` exposure) **doubled immediate L11 router flips (`0.50% → 0.98%`)** that cascaded through all 53 later layers, whereas clean `2/2` on the coldest 64 contrast experts in L40 (`6.5%` exposure, right inside the `L32–47` domain-specialization peak!) caused minimal downstream disruption! *(Note: an earlier `v1` run in `e060a1b` had an in-place Hessian mutation bug that artificially inflated L40 error by ~48% and falsely favored `fixed_128`; fixing `H.clone()` in `v2` resolved it cleanly.)*
5. **Zero-Leak Output-Energy (`P_e`) vs `gate²` Check (`data/energy-ranking/` & `data/placement-v2/energy_with_tool_30.csv`):**
   - Computing `P_e = Σ g² · mean(y_shipped²)` strictly on fit activations (`371,889` tokens) and scoring on dev (with and without our explicit 30% fit tool-mass term across `k = 2, 3, 4, 6, 8` of 16) confirmed `gate²` + tool protection matches/beats `P_e` on tool SSE across `32–64` experts/layer (`7.52 vs 7.24`, `16.90 vs 22.26`, `26.42 vs 39.06`), so re-running a full 5.5M-token local energy pass is not needed.
6. **2M Aggregate Context Placement, DSpark 32K Ring Optimization & Dual-Socket NUMA (`data/placement-2m/` & `data/placement-v2/`):**
   - **Free `+8.29 GiB/GPU` KV win ([detailed DSpark 32K ring design note](docs/DSPARK_32K_RING_OPTIMIZATION.md)):** Currently Ergo + `dspark` stores DSpark's 5 BF16 draft KV layers (`5.00 KiB/tok/GPU`) inside the global paged `kv_packed` table (`24.80 GiB/GPU` at 2M aggregate tokens) even though DSpark only attends to a causal `32,767`-token window. Moving DSpark KV into a bounded `32,768`-token circular ring buffer saves **`8.29 GiB/GPU`** (`33.15 GiB` across 4 GPUs on 8 live sequences), lifting the 2M-token routed ceiling from `61.5 GiB` to **`67.3–69.3 GiB/GPU`** in BF16 (or `69.2–70.2 GiB/GPU` with an FP8 ring; exact 48-row accounting in [`data/placement-v2/dspark_ring_kv.csv`](data/placement-v2/dspark_ring_kv.csv), including full-row vs live-only continuation tradeoffs and wraparound/over-window prefill gotchas!).
   - **Dual-socket NUMA mirroring:** True 63-layer end-to-end step p95 simulation (`data/placement-v2/numa_step_p95.csv`) proves **full NUMA mirroring across both EPYC sockets + dynamic 2-socket dispatch (`mirrored_dyn`, ~840 GB RAM)** achieves `97%–99.6%` of ideal `900 GB/s` and beats static socket sharding (`sharded_stat`) by **`−14% to −19%` on true step p95** (`20.15` vs `23.93 ms` at `C1 W9 67G`; `86.55` vs `97.96 ms` at `C8 W9 67G`). ([Full Exp 1–3 report](docs/EXPERIMENTS_1_2_3_REPORT.md))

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

#### End-to-End Validation Suite (Dec 14 Overnight GPU Runs — [`OVERNIGHT_GPU_EXPERIMENTS_REPORT.md`](docs/OVERNIGHT_GPU_EXPERIMENTS_REPORT.md))

We validated three major follow-up questions end-to-end on the RTX 4090 (pristine `H.clone()`, exact `0.000000` repeat drift):

1. **Whole-layer `L40` equal-byte (`3.00 bpw` / `6,144 MiB`) bit-swapping (`data/overnight-l40-bitswap/` — *corrected framing*):**
   ![Whole-layer L40 equal-byte bit-swap](charts/overnight-l40-bitswap.png)
   - *Methodological note:* Our first draft reported `−20.4%` vs `fresh_44`, which we subsequently caught as mostly a **shared-tensor reference artifact** (`three_bucket_64` and `two_bucket_128` share byte-identical `4/4` tensors with `fresh_44` for `59%–82%` of traffic). Scored against **unbiased `shipped` 3.25 (`4/4`, zero shared tensors)** and true BF16 local RMS, **`three_bucket_64` (`64×2/2 + 128×3/3 + 64×4/4`)** is the only arm beating `uniform_33` on true BF16 local RMS (`8.19%` vs `8.47%`, `−6.5%` MSE) and trends mildly better on unbiased `KL_ship` (`−3.5%` Asst, `−16.7%` Tool; overall CIs cross zero), whereas **`two_bucket_128`** hurts (`+21%` BF16 MSE, **`+19.0%*` `4K–8K` `KL_ship`**). Full BF16 teacher KL is needed to measure the true magnitude cleanly.
2. **5-layer simultaneous early cascade stress test (`L1, L3, L4, L5, L7` down-only → `2/2`, `data/overnight-early5-cascade/`):**
   ![5-layer simultaneous early cascade stress test](charts/overnight-early5-cascade.png)
   - **No runaway cascade and no sharp KL cliff up to `128`/layer (`3,072 MiB` saved):** Because any `L1` perturbation (even same-width `shipped` re-encoding) amplifies to a `~0.0034` nat butterfly-effect floor by `L63`, `shipped` (`0.00347`), `early_64` (`0.00341`), `early_96` (`0.00327`), and `early_128` (`0.00349`) all sit inside the same `L1` chaos band (`e128 − e64` Asst KL `+0.000084`, n.s.). The clean monotonic signals are gentle: immediate `L08` router flips climb `1.44% → 1.76% → 2.08%`, Tool Disagreement `0.573% → 0.586% → 0.648%`, and Tool NLL `0.32424 → 0.32453 → 0.32572` (`15/22` tool groups worse at `128` vs `64`, `+0.00148*`) — favoring a conservative `64–96`/layer cap (`≤18%` fit exposure) on early `2/3→2/2` layers.
3. **Complete 18-layer / 288-expert BF16 depth map (`L24, L28, L32, L48, L52, L56` added in `data/overnight-bf16-midlate/`):**
   ![Complete 18-layer 288-expert BF16 depth curve](charts/overnight-bf16-18layer.png)
   - Pinpoints the exact `2/3 ↔ 3/2` & `3/4 ↔ 4/3` reversal to **`L24 → L28`**: `L24` still favors `down` (`10/16`), **`L28` already flipped to `up`** (`3/2` wins `12/16`, **`4/3` beats `3/4` on `11/16`** — `−11.4%` RMS over HBP 3.25's `3/4` at zero extra bytes!), and **`L48, L52, L56` are unanimous `48/48` (100%!) for `up > down`**.
   - **High-ROI `4/3` goldmine in `L48–L56`:** `3/3 → 4/3` (`+4 MiB/expert`) yields **`5.78–6.67` KL-weighted `ΔRMS²`/bit (×10⁻³)** — capturing ~70% of full `4/4` MSE reduction for half the bytes!

#### Wave 2 Updates (Dec 14 — Unified Pure-VRAM & Residence-Aware DP, Hawk A/B/C, & BF16 Teacher Checks)

- **Unified Scale-Calibrated Optimizer — Pure-VRAM (`2.75 / 2.90 / 3.08 bpw`) & 4x96 GiB EP4+CPU Residence-Aware (`67–76 GiB/GPU`) ([`CLAUDE_RESIDENCE_DP_SUMMARY.md`](docs/CLAUDE_RESIDENCE_DP_SUMMARY.md), [`data/residence-dp/`](data/residence-dp/)):**
  - Combines Hawk’s 63-layer `depth.csv` rescaled to our 18-layer / 288-expert joint BF16 pilot, measured `ΔE` for all 510 measured experts, 95% source-group bootstrap UCBs, single-expert caps, and tool CVaR-90 guardrails (`tools/claude_residence_dp.py`).
  - **Pure-VRAM (`--no-offload`, zero CPU offload, speed-matched):** `2.90 bpw` `DP 3-pair SM` hits **`1.001 / 1.052` work, `0.998 / 1.034` tool** (native `3.25 = 1.000`, vs `cap160`'s `1.182 / 1.240`); `3.08 bpw` uses only `378.3 GiB` for **`0.946 / 0.981` work, `0.957 / 0.977` tool** (`2-pair SM` stays within ~1.5%!).
  - **4x96 GiB EP4+CPU Residence-Aware:** Restoring CPU-resident `2/2` experts (90–96% of all `L32–63` `2/2`s live in host RAM, and Zen 5 AVX-512 `exl3_kernels.hpp` has width-invariant decode instructions!) lets `residence_dp_3pair` beat native `3.25` error at the `67 GiB/GPU` 2M-KV floor (**`0.964 / 0.997` work, `0.905 / 0.957` tool**) while actually running **faster at `C8T9`** (`72.50` vs `74.05 ms`)!
- **Hawk A/B/C Forward Splice (`data/hawk-abc/`, `1,792 MiB` saved/arm, `0.000000` repeat drift):** `A_cap160` (`160/32`) edged `B_split` (`128/48`) and `C_tool` (`128/48` + 8 L40 tool swaps) on tool KL (`0.00236` vs `0.00291`/`0.00296` `KL_ship`; `0.00208` vs `0.00226`/`0.00236` `KL_fresh`) and NLL, while `KL_ship` and `KL_fresh` flipped sign on assistant/long-tool — motivating true BF16 teacher rescoring.
- **Streamed Full-Model BF16 Teacher Pass + Instant Ceiling Checks (`data/bf16-teacher-checks/`):**
  - Streamed all 2.2 TB of `Amazon-FMR/Ergo-bf16 @ 173c7520` through a single 24 GB RTX 4090 (`6.54 GiB` peak VRAM, `99.62%` L1 top-8 overlap vs 3.25; Teacher dev NLL **`0.64063`** Asst / **`0.32549`** Tool / **`0.79523`** Non-Tool).
  - **`lm_head` 6-bit vs BF16 (settled — keep 6-bit!):** `KL(BF16 || 6b)` is only **`0.000091` Asst / `0.000041` Tool / `0.000026` `4K–8K` Tool**.
  - **19-layer held-out Router-Bias & Ridge-`W_gate` ceiling test (cleanly falsified!):** `router_bias` hurt 18/19 layers and ridge `W_gate` recovered **`0.000%`** of flips across all 11 layers `L24–L63` — deep router flips are input-dependent chaotic noise, not a linear bias.

### Wave 3 Update (Dec 15, 2026) — True BF16-Teacher Splices, 28-Layer Map, 662k Broad Tool Sweep & Production Manifests

Four full 4090 GPU stages + Claude's CPU production prep ([`WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md`](docs/WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md) · **[`CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md`](docs/CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md)** *(important corrections & neutral `v2.1` cross-scoring — **v1** recommended over v2!)* · [`CLAUDE_PRODUCTION_PREP_SUMMARY.md`](docs/CLAUDE_PRODUCTION_PREP_SUMMARY.md)):

![Wave 3 True BF16-Teacher Splices](charts/wave3-bf16-teacher-splices.png)

![Wave 3 28-Layer BF16 Map and Stage 4 Zero-Leak Recall](charts/wave3-28layer-bf16-map.png)

1. **Stage 1A (`L40` Bit-Swap vs. True BF16 Teacher, [`data/wave3-bf16-rescore/l40-bitswap/`](data/wave3-bf16-rescore/l40-bitswap/)):**
   - Removing shared-tensor `KL_fresh` bias completely overturned the earlier `L40` ranking: **`uniform_33` (`256 × 3/3`, `6,144 MiB`) won #1 overall (`0.009355` Asst, `0.005816` Tool — matching shipped `4/4`'s `0.005823`!)** and beat `three_bucket_96` (`+0.000478*`), `two_bucket_128` (`+0.000417*`), and `asym_43` (`+0.000233*`) significantly (`p < 0.05`) on Tool KL. Don't smash 96–128 late-layer experts to `2/2`.
2. **Stage 1B (`Exp 3` + Hawk `A/B/C` vs. True BF16 Teacher, [`data/wave3-bf16-rescore/l10-l40-combined/`](data/wave3-bf16-rescore/l10-l40-combined/)):**
   - Moving `256 MiB` from `L40` back to `L10` (`A: 160/32 → B/C: 128/48`) **won significantly on `tool/513–8192` true BF16 KL (`−0.000575*` for B, `−0.000554*` for C, `p < 0.05`)**, confirming Hawk's depth move! `C` (keep `L40 e155`) vs `B` (demote `e155`) was flat noise (`+0.000021`, CI `[−0.00008, +0.00010]`).
3. **Stage 2 (15-Layer / 78-Expert Spot Checks → 28 Empirical BF16 Layers / 364 Unique Experts, [`data/wave3-spotchecks/`](data/wave3-spotchecks/)):**
   - Pinpointed the exact `down > up → up > down` phase transition to **`L26 → L27`** (`L33–L61`: **`81/82 = 98.8%`** for `4/3 < 3/4`!).
   - Caught three big interpolation residuals: **`L02` +40% over-predicted** (`0.0929` vs `0.1295` → ~2× easier!), **`L26` (`0.2218` vs `0.1824`) & `L61` (`0.1929` vs `0.1591`) −18% under-predicted** (~45% costlier!), plus flagged `L39 e183` (`+18.7%` RMS → keep!).
4. **Stage 3 (`L24 + L28` Mid-Layer Cascade & `3/4 → 4/3` Flip vs. True BF16 Teacher, [`data/wave3-midlayer-l24-l28/`](data/wave3-midlayer-l24-l28/)):**
   - Mid-layer `L16–L31` demotion is smooth & cascade-free all the way to `144` experts/layer (`L60` overlap `89.0% → 88.2% → 87.2%`; `d144 − d64` Asst KL `+0.00005`, NS).
   - **`mid_d96_flip43` (cold-96 → `2/2` in both + hot-160 `L28 → 4/3`, saving `1,920 MiB`) beat `mid_d96_native` significantly (`p < 0.05`) on BOTH Assistant (`−0.000358*`) AND Tool (`−0.000906*`) BF16 KL** — beating shipped `3.25` (`0.009125` vs `0.009258` Asst, `0.005495` vs `0.005823` Tool)!
5. **Stage 4 (661,852-Token Fresh Zero-Leak Broad Tool-Call & Coding Sweep up to 16K, [`data/wave3-broad-tool-sweep/`](data/wave3-broad-tool-sweep/)):**
   - 4 fresh ungated HuggingFace agentic/SWE datasets (0 fit / 0 dev / 0 eval overlap) scored across 7 sub-slices (`tool_delims`, `tool_body_json`, `reasoning_pre_tool`, `code_diff_bash`, `error_recovery`, `long_ctx_4k_16k`, + burstiness): caught **`82/90` (91.1%) work in top-32 / `87/90` (96.7%) in top-64** and jumped from **`0/35 → 16/35` (45.7%) on stealth tool specialists**.
6. **Production Build Manifests ([`data/production-prep/`](data/production-prep/)):**
   - 5 SHA256-verified, build-ready JSON manifests: **4x96 GiB EP4+CPU single-checkpoint nested elastic `67 ↔ 76 GiB/GPU`** (`381.74 GiB` routed / `406.26 GiB` total, fresh EP4 co-activation ranks) + **Pure-VRAM `2.90 SM` & `3.08 SM`** (broad-mix & `_agentic_guard` for Hawk / RunPod!), plus full 63-layer BF16 router-margin & cold-hot audits.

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
- **Detailed technical notes:** **[`CLAUDE_BUY_SELL_MARGIN_MAP.md`](docs/CLAUDE_BUY_SELL_MARGIN_MAP.md)** *(Latest: zero-proxy empirical per-bit buy/sell map + 3.08 v2 BF16 eval + RunPod validation ladder!)* · [`WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md`](docs/WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md) · **[`CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md`](docs/CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md)** *(important corrections & neutral `v2.1` cross-scoring — **v1** recommended over v2!)* · [`CLAUDE_PRODUCTION_PREP_SUMMARY.md`](docs/CLAUDE_PRODUCTION_PREP_SUMMARY.md) · [`CLAUDE_RESIDENCE_DP_SUMMARY.md`](docs/CLAUDE_RESIDENCE_DP_SUMMARY.md) · [`OVERNIGHT_GPU_EXPERIMENTS_REPORT.md`](docs/OVERNIGHT_GPU_EXPERIMENTS_REPORT.md) · [`DSPARK_32K_RING_OPTIMIZATION.md`](docs/DSPARK_32K_RING_OPTIMIZATION.md) · [`EXPERIMENTS_1_2_3_REPORT.md`](docs/EXPERIMENTS_1_2_3_REPORT.md) · [`ERGO_290_DECISION.md`](docs/ERGO_290_DECISION.md) · [`ERGO_OVERNIGHT_RESULTS.md`](docs/ERGO_OVERNIGHT_RESULTS.md) · [`HBP_V2_PER_EXPERT_NOTE.md`](docs/HBP_V2_PER_EXPERT_NOTE.md) · [`DENSE_6BIT_VS_5BIT_ROI.md`](docs/DENSE_6BIT_VS_5BIT_ROI.md) · [`ROUTING_METHODS.md`](docs/ROUTING_METHODS.md)
- **Raw aggregate data:** [`data/buy-sell-map/`](data/buy-sell-map/) · [`data/hbp-308v2-bf16-eval/`](data/hbp-308v2-bf16-eval/) · [`data/claude-wave3-review/`](data/claude-wave3-review/) · [`data/wave3-bf16-rescore/`](data/wave3-bf16-rescore/) · [`data/wave3-spotchecks/`](data/wave3-spotchecks/) · [`data/wave3-midlayer-l24-l28/`](data/wave3-midlayer-l24-l28/) · [`data/wave3-broad-tool-sweep/`](data/wave3-broad-tool-sweep/) · [`data/production-prep/`](data/production-prep/) · [`data/residence-dp/`](data/residence-dp/) · [`data/hawk-abc/`](data/hawk-abc/) · [`data/bf16-teacher-checks/`](data/bf16-teacher-checks/) · [`data/routing/v2/`](data/routing/v2/) · [`data/pilot-192/`](data/pilot-192/) · [`data/overnight-bf16-midlate/`](data/overnight-bf16-midlate/) · [`data/overnight-l40-bitswap/`](data/overnight-l40-bitswap/) · [`data/overnight-early5-cascade/`](data/overnight-early5-cascade/) · [`data/early-splice/`](data/early-splice/) · [`data/cross-forward/`](data/cross-forward/) · [`data/l10-l40-union/`](data/l10-l40-union/) · [`data/energy-ranking/`](data/energy-ranking/) · [`data/placement-2m/`](data/placement-2m/) · [`data/placement-v2/`](data/placement-v2/) · [`data/check-290/`](data/check-290/) · [`data/ep4-replay/`](data/ep4-replay/)
- **Reproduce everything on CPU (Python 3.11 + NumPy):**
  ```bash
  python scripts/analyze_routes.py
  python scripts/kl_budget_check.py
  python scripts/inspect_study.py
  ```
