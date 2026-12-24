# Wave 7 Final Results — Ergo 1.1T (`3.08bpw` Class)

**Live Interactive Atlas:** <https://keithdawson.github.io/ergo-tiered-exl3-study/>  
**Hugging Face Weights (weights only, no serving cores):**
- **Arm A (`mul1`):** <https://huggingface.co/keithdawson/Ergo-EXL3-3.08bpw-Agentic>
- **Arm B (`cptc-e2m5-q6-l16`):** <https://huggingface.co/keithdawson/Ergo-EXL3-CPTC-E2M5-3.08bpw-Agentic>
- **Code & CUDA Kernels:** [`../wave7/`](../wave7/README.md) · **Aggregates:** [`../data/wave7/`](../data/wave7/)

> **Evaluation Scope:** All metrics below are on the non-sealed **`v3/dev` panel (`89` families / `66,306` assistant tokens)** scored against the exact `Amazon-FMR/Ergo-bf16` teacher, with `30,000` paired family bootstrap draws. **No sealed evaluation sets (`v2/eval`, `v2/pools`, `score_id`, `score_ood`) have been run or unsealed.** Intervals are descriptive and unadjusted for multiplicity.

---

## 1. The Three Full 64-Layer Arms

All three checkpoints are **`~409.70 GiB` total on disk** (within 2 MB of each other), with exact `BF16` `lm_head` and `F32` embeddings:

| Arm | HF Repo | Codebook | Dense / Attn / Shared Widths | Routed Widths / Size | Purpose |
|---|---|---|---|---|---|
| **Hawk-Match (Arm C)** | *(control only)* | `mul1` | 6-bit L0–6, 5-bit L7–63 | Hawk `3.08v2` widths (`3.0556` bpw / `385.0 GiB`) | 1:1 width-matched baseline separating our calibration/pipeline from `@hawkbearpig`'s `3.08v2` |
| **Arm A** | `Ergo-EXL3-3.08bpw-Agentic` | `mul1` | **6-bit L0–63** | Targeted 90-domain layout (`3.0405` bpw / `383.1 GiB`) | Pure recipe & allocation test vs Hawk-Match |
| **Arm B** | `Ergo-EXL3-CPTC-E2M5-3.08bpw-Agentic` | `cptc-e2m5-q6-l16` | **6-bit L0–63** | Identical to Arm A (`3.0405` bpw / `383.1 GiB`) | Pure trellis codebook test vs Arm A |

**Arm A / B 90-domain priority weighting:** Agentic/SWE (`50%`), Systems/HW/RE (`32%`), STEM (`15%`), 8 protected languages (`3%`: `de, ru, zh, fa, ja, fr, ar, ko`), and `0%` weight on **18 contrast languages** (`cs, da, el, es, fi, hi, hu, id, it, nl, no, pl, pt, sv, th, tr, uk, vi`) and **34 contrast subjects** (cooking, fashion, sports, travel, fiction, etc.). Freed bits funded 4-bit experts in sensitive late layers at the same total checkpoint size.

![Where the Bits Moved: Arm A/B Targeted Allocation vs. Hawk 3.08v2](../charts/wave7-allocation-map.png)

---

## 2. Single RTX 4090 Build Constraints

All three 64-layer checkpoints were quantized on a **single RTX 4090 (`24 GiB` VRAM / `47 GiB` host RAM)**:
- Streamed `2.2 TB` of `BF16` weights in **2-layer chunks** with 3-shard prefetch/delete staging.
- Disk-memmapped **`2 × 20 GiB` `F32` activations** (`654k` tokens, `plain_rows=65,536`).
- Pinned at **`20.39 GiB` VRAM / `~86 GiB` virtual commit** (`~19h` per 64-layer arm, `~410 GiB` archived between arms).
- These constraints precluded multi-million-token calibration sweeps, full-model QAT, and rapid iteration.

---

## 3. Complete `v3/dev` Leaderboard (Non-Sealed Dev, vs. Exact BF16 Teacher)

![Ergo 1.1T Wave 7 v3/dev Quality vs. Exact BF16 Teacher](../charts/wave7-leaderboard.png)

Format: **`KL` / `Top-1 Disagreement`** (lower is better). `data/wave7/wave7.json` holds exact full-precision values for A, B, Hawk-Match (Arm C), and `Hawk 3.08v2`, plus layer-by-layer router drift and paired bootstrap intervals.

| Slice | Families | Asst Tokens | **Arm A** (`mul1`) | **Arm B** (`CPTC-E2M5`) | **Hawk-Match (Arm C)** | **Hawk `3.08v2`** | Arm2 *(ref)* | Hawk `3.25` *(ref)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All assistant tokens** | 89 | 66,306 | **0.010709** / 0.026272 | 0.011030 / **0.025458** | 0.011595 / 0.027268 | 0.010867 / 0.026257 | 0.011495 / 0.026287 | 0.010897 / 0.027614 |
| **English** *(91.7%)* | 70 | 60,825 | 0.007596 / 0.022145 | **0.007514** / **0.021340** | 0.008228 / 0.023198 | 0.007621 / 0.021899 | — | — |
| **Agentic target** | 10 | 38,668 | **0.004598** / 0.016215 | 0.004643 / **0.015439** | 0.005087 / 0.017353 | 0.004856 / 0.016241 | — | — |
| **Tool calls** | 10 | 18,715 | **0.002529** / 0.005236 | 0.002711 / **0.004702** | 0.002889 / 0.004969 | 0.002883 / 0.005664 | — | — |
| **Reasoning** | 7 | 11,769 | 0.007132 / 0.026850 | **0.006882** / **0.025151** | 0.007761 / 0.030249 | 0.007086 / 0.027190 | — | — |
| **Positions `8–16K`** | 7 | 14,671 | **0.004169** / 0.016222 | 0.004447 / 0.015814 | 0.004810 / 0.016836 | 0.004772 / **0.015677** | — | — |
| **Multilingual** *(8.3%)* | 19 | 5,481 | **0.045255** / 0.072067 | 0.050041 / **0.071155** | 0.048964 / 0.072432 | 0.046890 / 0.074621 | — | — |

On **`all_english`**, Arm B also achieved the lowest NLL across the evaluated models (`0.584974`).

### Paired Relative Differences (All Assistant Tokens, 30k Family Bootstrap)

| Comparison | KL Δ (95% CI) | Disagreement Δ (95% CI) |
|---|---:|---:|
| **Arm B vs Arm A** *(pure codebook)* | `+3.0%` `[−1.4%, +9.4%]` | `−3.1%` `[−7.4%, +1.6%]` |
| **Hawk-Match (C) vs Arm A** *(recipe + dense)* | **`+8.3%`** `[+3.1%, +16.4%]` | `+3.8%` `[−1.6%, +9.3%]` |
| **Hawk-Match (C) vs Arm B** *(both)* | **`+5.1%`** `[+0.5%, +10.2%]` | **`+7.1%`** `[+0.6%, +13.2%]` |
| **Hawk-Match (C) vs Hawk `3.08v2`** *(pipeline only)* | **`+6.7%`** `[+1.9%, +13.1%]` | `+3.8%` `[−1.8%, +10.0%]` |

*(Equivalently, **Arm A vs Hawk-Match (C)** is `−7.64%` overall, `−7.68%` English, `−9.62%` agentic target, `−12.46%` tool calls, and `−13.33%` at `8–16K` positions.)*

---

## 4. Three Main Takeaways

1. **Recipe & allocation win (Arm A vs Hawk-Match, both `mul1`):** Keeping 6-bit dense/attn/shared across all 64 layers and reallocating bits away from contrast domains/languages cut KL by **`−7.64%` overall**, **`−9.62%` on agentic target**, **`−12.46%` on tool calls**, and **`−13.33%` at `8–16K` positions** — overcoming the pipeline gap to edge `Hawk 3.08v2` on overall, English, agentic, tool-call, and `8–16K` KL. *(Note: A vs Hawk-Match changes dense widths on L7–63 as well as routed expert widths, so it measures the full recipe rather than per-expert targeting alone.)*
2. **Calibration / pipeline gap (Hawk-Match vs Hawk `3.08v2`, identical widths):** On identical per-expert and dense widths, our single-4090 calibration/pipeline scored **`+6.71%` worse overall KL** (`[+1.9%, +13.1%]`) and `+7.97%` worse on English (`[+1.3%, +16.1%]`) than `@hawkbearpig`'s `3.08v2`. Subtracting out that gap makes the magnitude of Arm A and Arm B's allocation/codebook gains clear.
3. **CPTC codec trade-off (Arm B vs Arm A, identical widths):**
   - **Per-rate encoder error (strongest at `K=4`, worse at `K=6`):** Across all 64 layers (`work_records` + `wave7.npz`), CPTC lowered per-expert routed down-projection proxy error on **97.5%** of experts (median **`−2.7%`**), peaking at **4-bit (`K=4`)**, but **flipped worse on `253/256` (`98.8%`) 6-bit (`K=6`) dense/attention/shared tensors**:

     | Width / Tensor Group | Count | Median `proxy` Δ (B vs A) | Median `werr` Δ | % B < A |
     |---|---:|---:|---:|---:|
     | **`K=2` routed `down_proj`** | 909 | **`−1.92%`** | — | 98.9% |
     | **`K=3` routed `down_proj`** | 11,907 | **`−2.67%`** | — | 97.7% |
     | **`K=4` routed `down_proj`** | 3,312 | **`−3.63%`** | — | 96.5% |
     | **`K=6` `attention.wo`** | 64 | `+4.06%` | `+1.99%` | 4.7% |
     | **`K=6` `attention.wqkv`** | 64 | `+5.66%` | `+2.78%` | 0.0% |
     | **`K=6` L0 `feed_forward.up/down`** | 2 | `+7.00%` / `+7.09%` | `+3.44%` / `+3.53%` | 0.0% |
     | **`K=6` `shared_up`** | 63 | `+7.15%` | `+3.50%` | 0.0% |
     | **`K=6` `shared_down`** | 63 | `+7.30%` | `+3.54%` | 0.0% |
     | **All `K=6` tensors** | **256** | **`+6.47%`** | **`+3.16%`** | **1.2%** |

     ![CPTC (E2M5 Q6 L16) vs. mul1 Encoder Error by Bit Width](../charts/wave7-cptc-by-rate.png)

   - End-to-end on `v3/dev`, Arm B ranked **#1 on English (`0.007514` / `0.021340` / `0.584974` NLL)**, **#1 on overall disagreement (`0.025458`)**, **#1 on reasoning (`0.006882` / `0.025151`)**, and **#1 on agentic disagreement (`0.015439`)**.
   - **Trade-off:** On the 19 OOD multilingual rows (`8.3%` of tokens), Arm B was **`+10.58%` worse KL than Arm A** (`0.050041` vs `0.045255`, CI `[+2.1%, +23.5%]`), explaining **more than 100%** of B's total `+3.0%` pooled KL gap.
   - **Hybrid B.a splice diagnostic (`mul1` K6 + `cptc` K2–4):** Motivated directly by the `K=6` regression above, replacing B's 256 `K=6` dense/attention/shared tensors with A's `mul1` `K=6` tensors recovered ~1/3 of B's multilingual KL excess (`+10.58% → +7.11%`) with no English or agentic upside — ruling out a ~19h rebuild of Arm B. For a **fresh** CPTC build, keeping `K=6` on `mul1` and applying CPTC to `K=2–4` (especially `K=4`) is the natural split.

---

## 5. Weights Only — No Serving Cores Included

No pre-built serving cores are included with the Hugging Face checkpoints:
- **Arm A (`Ergo-EXL3-3.08bpw-Agentic`):** Standard EXL3 `mul1` (`BF16` `lm_head`, `F32` embeddings). Reference: `exllamav3` (`b1adc573`) / [`hyperflare-inference` (`ergo-tiered-exl3`)](https://github.com/keithdawson/hyperflare-inference/tree/ergo-tiered-exl3).
- **Arm B (`Ergo-EXL3-CPTC-E2M5-3.08bpw-Agentic`):** Keeps EXL3 `16x16` tile framing and swaps **only** the `state -> value` LUT per `codec.json`. **Not** compatible with stock `mul1` or Eidonix `E2M1` kernels. Reference: [`ModelCloud/GPTQModel`](https://github.com/ModelCloud/GPTQModel/tree/adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4) (`cptc.py`, `cptc_kernels.cu`) + [`../wave7/`](../wave7/README.md).

## 6. Third-Party Attributions

- **CPTC (`arXiv:2611.22019`) & `cptc-e2m5-q6-l16` LUTs/reference kernel:** [`ModelCloud/GPTQModel`](https://github.com/ModelCloud/GPTQModel) @ `adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4` (Apache-2.0).
- **Fused LUT Viterbi CUDA kernels & driver loader:** ExLlamaV3 `1.6.8` (`Turboderp`, MIT).
- Full license texts: [`../wave7/cptc-accel/NOTICE.md`](../wave7/cptc-accel/NOTICE.md).
- Base model license: Amazon Ergo Open-Weights License (`LICENSE.md` in each model repository).
