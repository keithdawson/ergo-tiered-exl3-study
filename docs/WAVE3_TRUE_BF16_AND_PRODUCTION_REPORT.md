# Wave 3 Report: True BF16-Teacher Splices, 28-Layer Calibration Map, Broad Tool-Call Sweep & Production Manifests

**Date:** 2026-12-15  
**Hardware:** Single RTX 4090 (24 GB VRAM) + CPU-only production prep  
**Reference Teacher:** Exact full-model BF16 forward pass (`Amazon-FMR/Ergo-bf16 @ 173c7520`) cached on the 38-session / 136,446-token agentic dev panel (`KL(BF16_teacher || arm)` with **zero shared-tensor bias**).

![Wave 3 True BF16-Teacher Splices](../charts/wave3-bf16-teacher-splices.png)

---

## Executive Summary

Wave 3 ran **4 consecutive GPU experiments (~7.5 GPU-hours, 100% exit code 0, `0.000000` repeat drift on every forward pass)** plus **Claude's CPU-only production prep**, settling every open question before full 63-layer quantization:

1. **Stage 1A (`L40` Bit-Swap vs. True BF16 Teacher):** Scoring against the actual BF16 model **overturned the earlier shared-tensor `KL_fresh` illusion**. Inside late layer `L40` at equal `6,144 MiB`, **`uniform_33` (`256 × 3/3`) won #1 overall (`0.009355` Asst, `0.005816` Tool — matching shipped `4/4`'s `0.005823`!)** and beat `three_bucket_96` (`+0.000478*`), `two_bucket_128` (`+0.000417*`), and `asym_43` (`+0.000233*`) significantly (`p < 0.05`) on Tool KL. **Rule:** Never smash 96–128 late-layer experts to `2/2` to fund `4/4` upgrades; keep a `3/3` floor on GPU in late layers (and keep cold late experts at `3/3`–`4/4` in CPU RAM on Pandora).
2. **Stage 1B (`Exp 3` + Hawk's `A / B / C` vs. True BF16 Teacher):** Moving `256 MiB` from `L40` back to `L10` (`A: 160/32 → B/C: 128/48`) **won significantly on `tool/513–8192` true BF16 KL (`−0.000575*` for B, `−0.000554*` for C, `p < 0.05`)**, confirming Hawk's depth hypothesis. Meanwhile, `C` (keeping `L40 e155`) vs. `B` (demoting `e155`) was flat noise (`+0.000021`, CI `[−0.00008, +0.00010]`)—light `32–48` late demotions sit inside the residual noise floor, whereas `96–128` (Stage 1A) breaks Tool KL.
3. **Stage 2 (15-Layer / 78-Expert GPU-Margin Spot Checks → 28 Measured BF16 Layers / 364 Unique Experts):**
   - Pinpointed the exact `down > up → up > down` phase transition to **`L26 → L27`** (`L02–L24`: `down > up`; `L26`: 3/6 tie; `L27`: 5/6 `4/3`; **`L33–L61`: 81/82 = 98.8% for `4/3 < 3/4`**!).
   - Caught three major interpolated-layer residuals in `error_model.json`: **`L02` was +40% over-predicted** (`0.0929` vs `0.1295` → ~2× easier in squared error!), while **`L26` (`0.2218` vs `0.1824`) and `L61` (`0.1929` vs `0.1591`) were −18% under-predicted** (~45% more expensive in squared error!).
   - Audited Claude's 7 named GPU-margin spot checks: flagged `L39 e183` (`+18.7%` RMS / `+41%` SSE → keep!) and `L26 e250` (`+21.3%`), while confirming `L28 e252` (`−35.5%`), `L33 e083` (`−41.4%`), and `L53 e100` (`−41.4%`) are far cheaper than modeled.
4. **Stage 3 (`L24 + L28` Mid-Layer Cascade & `3/4 → 4/3` Flip Verification vs. True BF16 Teacher):**
   - **Mid-layer `L16–L31` demotion is smooth and cascade-free all the way to `144` experts/layer (`~24–25%` routing share):** `L60` router overlap drops linearly (`89.0% → 88.2% → 87.2%`) and `d144 − d64` Asst KL is flat (`+0.00005`, NS).
   - **Zero-byte `3/4 → 4/3` flip proven end-to-end against BF16 teacher:** `mid_d96_flip43` (cold-96 `→ 2/2` in `L24` & `L28`, remaining 160 `L28` flipped `3/4 → 4/3`, saving `1,920 MiB`) **beat `mid_d96_native` significantly (`p < 0.05`) on BOTH Assistant (`−0.000358*`) AND Tool (`−0.000906*`) BF16 KL**—scoring `0.009125` Asst / `0.005495` Tool, actually **beating HBP's shipped `3.25` (`0.009258` / `0.005823`)** while saving `1.9 GiB` in two layers!
5. **Stage 4 (661,852-Token Fresh Zero-Leak Broad Tool-Call & Coding Routing Sweep, up to 16K context):**
   - Swept 4 fresh, ungated HuggingFace agentic/SWE datasets (`hermes_fc`, `hermes_reason`, `glaive_v2`, fresh `swe_smith` — **0 fit, 0 dev, 0 eval overlap**) across all 63 layers and 7 sub-slices (`tool_delims`, `tool_body_json`, `reasoning_pre_tool`, `code_diff_bash`, `error_recovery`, `long_ctx_4k_16k`, plus single-session burstiness).
   - **Zero-leak recall on Claude's held-out dev stealth specialists:** caught **`82/90` (91.1%) work in top-32 / `87/90` (96.7%) in top-64**, and jumped from **`0/35 → 16/35` (45.7%) on stealth tool specialists** (every fit-only rule previously scored `0/35`).
   - Settled `L40 e155`: ranked `186–250/256` across all 7 fresh sub-slices—confirming it is a hyper-specific dev-session quirk (matching Stage 1B's flat `C − B` result) and reinforcing why structural late-layer protection (`3/3` GPU floor / CPU RAM residency) complements broad routing sweeps.
6. **Production Prep & Build Manifests (Claude, CPU-Only):**
   - Verified 5 build-ready, SHA256-checked manifests: **Pandora single-checkpoint nested elastic `67 ↔ 76 GiB/GPU`** (`381.74 GiB` routed / `406.26 GiB` total, fresh EP4 co-activation ranks, beats CPU-restored control at every cap) + **Pure-VRAM `2.90 SM` & `3.08 SM`** (broad-mix and `_agentic_guard` variants for Hawk / RunPod!).

![Wave 3 28-Layer BF16 Map and Stage 4 Zero-Leak Recall](../charts/wave3-28layer-bf16-map.png)

---

## Detailed Tables

### Stage 1A: Whole-Layer `L40` Bit-Swap vs. True BF16 Teacher (`KL(BF16 || arm)`)

| `L40` Arm (all `6,144 MiB` except `4/4` = `8,192 MiB`) | Asst `KL(BF16)` ↓ | Tool `KL(BF16)` ↓ | Δ Tool vs `uniform_33` (95% CI) | Non-Tool `KL(BF16)` ↓ |
|---|---:|---:|---|---:|
| `shipped` / `repeat` (`0.000000` drift) | `0.009258` | `0.005823` | — | `0.010943` |
| `fresh_44` (our fresh `4/4`) | **`0.009189`** | **`0.005696`** | `−0.000120` `[−0.00035, +0.00059]` | `0.010903` |
| **`uniform_33` (`256 × 3/3`)** | **`0.009355`** | **`0.005816`** | **Reference (#1)** | `0.011091` |
| `three_bucket_64` (`64×2/2 + 128×3/3 + 64×4/4`) | `0.009407` | `0.006049` | `+0.000233` `[−0.00001, +0.00087]` | `0.011055` |
| `asym_43` (`96×2/2 + 128×4/3 + 32×4/4`) | `0.009454` | `0.006049` | **`+0.000233*`** `[+0.00002, +0.00068]` | `0.011124` |
| `two_bucket_128` (`128×2/2 + 128×4/4`) | `0.009450` | `0.006233` | **`+0.000417*`** `[+0.00003, +0.00124]` | **`0.011028`** |
| `three_bucket_96` (`96×2/2 + 64×3/3 + 96×4/4`) | `0.009487` | `0.006294` | **`+0.000478*`** `[+0.00004, +0.00152]` | `0.011055` |

### Stage 1B: Combined `Exp 3` + Hawk `A / B / C` vs. True BF16 Teacher (`KL(BF16 || arm)`)

| Arm (`L10 / L40` at `2/2`) | Savings | Asst `KL(BF16)` ↓ | Tool `KL(BF16)` ↓ | Tool `513–8192` `KL(BF16)` ↓ | Tool `4K–8K` `KL(BF16)` ↓ |
|---|---:|---:|---:|---:|---:|
| `shipped` / `repeat` (`0.000000`) | 0 MiB | `0.009258` | `0.005823` | `0.004478` | `0.001786` |
| `fresh_native` (control) | 0 MiB | `0.009279` | `0.005894` | `0.004462` | `0.002070` |
| `exp3_bal_64_64` | 1,536 MiB | `0.008997` | `0.005613` | `0.004618` | `0.001930` |
| `exp3_fix_128_32` | 1,536 MiB | **`0.008983`** | **`0.004870`** | **`0.003497`** | **`0.001808`** |
| `hawk_A_160_32` | 1,792 MiB | `0.009131` | `0.005328` | `0.004199` | `0.001911` |
| **`hawk_B_128_48`** | 1,792 MiB | **`0.008987`** | **`0.004850`** | **`0.003623*`** (`−0.000575*` vs A) | `0.001906` |
| **`hawk_C_128_48_tool`** | 1,792 MiB | `0.009003` | `0.005006` | **`0.003644*`** (`−0.000554*` vs A) | `0.001948` |

### Stage 3: Mid-Layer `L24 + L28` Cascade & `3/4 → 4/3` Flip vs. True BF16 Teacher

| Profile (`L24 + L28`) | Savings | Asst `KL(BF16)` ↓ | Tool `KL(BF16)` ↓ | Tool `4K–8K` `KL(BF16)` ↓ | `L60` Overlap vs `fresh` |
|---|---:|---:|---:|---:|---:|
| `shipped` / `repeat` (`0.000000`) | 0 MiB | `0.009258` | `0.005823` | `0.001786` | `88.2%` |
| `fresh_native` (`L24 3/3 + L28 3/4`) | 0 MiB | **`0.008913`** | `0.005515` | `0.001975` | `100.0%` |
| `l28_flip_43` (all 256 `L28` → `4/3`) | 0 MiB | `0.009114` | `0.005791` | `0.002085` | `89.7%` |
| `mid_d64_native` | 1,280 MiB | `0.009295` | `0.005706` | `0.001948` | `89.0%` |
| `mid_d96_native` | 1,920 MiB | `0.009483` | `0.006401` | `0.002063` | `88.2%` |
| `mid_d144_native` | 2,880 MiB | `0.009345` | `0.005476` | `0.002103` | `87.2%` |
| **`mid_d96_flip43`** (`d96` + hot-160 `L28 → 4/3`) | **1,920 MiB** | **`0.009125*`** (`−0.000358*` vs `d96`) | **`0.005495*`** (`−0.000906*` vs `d96`) | **`0.001931`** | `87.6%` |

---

## Hardware Tradeoff Note: Why Dense/Attention Stays 6-Bit on Pandora vs. 5-Bit on 4× GB10

Ergo's non-routed trunk (64-layer attention `9.66 B` + dense L0 `0.54 B` + 63-layer shared experts `8.46 B` = **`18.66 B` active params**) reads **`13.03 GiB` per token at 6-bit**—**48.5% of all batch-1 memory traffic** (more than all 504 active routed experts combined at `12.37 GiB`!).
- On **4× GB10 (~1.09 TB/s aggregate LPDDR5X)**, dropping `L7–63` dense/attention from `6 → 5` bit saves `~2.1 GB` every token = **`~2.5 ms/token` (~7–8% faster batch-1 decode)**, justifying Hawk's `3.08` trade.
- On **Pandora (4× RTX PRO 6000 Blackwell, ~6–7 TB/s + `T=9` DSpark)**, `6 → 5` bit saves only `0.54 GiB/GPU` and `~0.04 ms/token` (`<1–2%` at `C1T9`, `<0.5%` at `C8T9`) while costing `+0.0025` tool KL (`3.25` vs `3.23`)—so keeping **6-bit attention + shared + head** is strictly superior on high-bandwidth GPUs.
